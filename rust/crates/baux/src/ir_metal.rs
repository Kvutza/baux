//! Live Apple M4 Metal 4 compile-audit & GPU parity tests for
//! `baux::ir::metal`.
//!
//! Every pattern is emitted by `emit_metal`, compiled through
//! `compile_audited` (spills and FP atomics must be 0), dispatched on the live
//! GPU and compared against an independent `f64` CPU reference.

use metal::{Buffer, MTLSize};

use super::*;
use crate::autotune::engine::AuditStats;
use crate::autotune::metal::compile_audited;
use crate::semantics::ir::cpu::eval_kernel;
use crate::semantics::ir::metal::{arg_words, emit_metal, emit_program, launch};
use crate::semantics::ir::ops;
use crate::semantics::ir::{
    Access, BufParam, DType, Dim, Expr, KernelSpec, Pattern, Program, ReduceOp, ScalarParam, Shape,
    TileSchedule, UnOp,
};

fn sym(n: &'static str) -> Dim {
    Dim::Sym(n)
}

fn bp(name: &'static str, dtype: DType, shape: Shape, access: Access) -> BufParam {
    BufParam {
        name,
        dtype,
        shape,
        access,
    }
}

fn sp(name: &'static str) -> ScalarParam {
    ScalarParam {
        name,
        dtype: DType::F32,
    }
}

fn rnd(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        })
        .collect()
}

/// Compile, audit and run `spec`; returns the audit after asserting 0 B spills
/// and 0 FP atomics.
fn run(
    spec: &KernelSpec,
    env: &[(&str, u32)],
    scalars: &[f32],
    bufs: &[&Buffer],
) -> Option<AuditStats> {
    let rt = Runtime::shared().ok()?;
    spec.validate().unwrap();
    let src = emit_metal(spec).expect(spec.name);
    let (pipe, stats) = compile_audited(&rt, &src, &[], spec.name, spec.name, PipeSpec::default())
        .unwrap_or_else(|e| panic!("{}: {e:?}\n{src}", spec.name));
    assert_eq!(stats.spill_bytes, 0, "{}: spills", spec.name);
    assert_eq!(stats.fp_atomics, 0, "{}: fp atomics", spec.name);
    let l = launch(spec, env).unwrap();
    let words = arg_words(spec, env, scalars).unwrap();
    let cmd = rt.queue.new_command_buffer();
    let enc = cmd.new_compute_command_encoder();
    enc.set_compute_pipeline_state(&pipe);
    for (i, b) in bufs.iter().enumerate() {
        enc.set_buffer(i as u64, Some(b), 0);
    }
    enc.set_bytes(
        bufs.len() as u64,
        (words.len() * 4) as u64,
        words.as_ptr().cast(),
    );
    enc.dispatch_thread_groups(
        MTLSize {
            width: u64::from(l.groups[0]),
            height: u64::from(l.groups[1]),
            depth: u64::from(l.groups[2]),
        },
        MTLSize {
            width: u64::from(l.threads),
            height: 1,
            depth: 1,
        },
    );
    enc.end_encoding();
    cmd.commit();
    cmd.wait_until_completed();
    eprintln!(
        "ir_metal {:>10}: regs={} smem={}B spills={}B atomics={}",
        spec.name, stats.regs, stats.smem, stats.spill_bytes, stats.fp_atomics
    );
    Some(stats)
}

fn out(b: &Buffer, n: usize) -> Vec<f32> {
    buffer_slice::<f32>(b, n).unwrap().to_vec()
}

fn check(name: &str, got: &[f32], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len());
    let mut worst = 0.0f64;
    for (g, w) in got.iter().zip(want) {
        worst = worst.max((f64::from(*g) - w).abs() / (1.0 + w.abs()));
    }
    eprintln!("ir_metal {name:>10}: max rel/abs err = {worst:.3e}");
    assert!(worst < 1e-4, "{name}: err {worst}");
    worst
}

fn check_f32(name: &str, got: &[f32], want: &[f32]) -> f64 {
    assert_eq!(got.len(), want.len());
    let mut worst = 0.0f64;
    for (g, w) in got.iter().zip(want) {
        worst = worst.max((f64::from(*g) - f64::from(*w)).abs() / (1.0 + f64::from(*w).abs()));
    }
    eprintln!("ir_metal {name:>14}: max rel/abs err = {worst:.3e}");
    assert!(worst < 1e-5, "{name}: err {worst}");
    worst
}

fn sched(bm: u32, bn: u32, bk: u32, threads: u32) -> TileSchedule {
    TileSchedule {
        bm,
        bn,
        bk,
        threads,
        sg: threads / 32,
        ..TileSchedule::default()
    }
}

#[test]
fn axpby() {
    let Ok(rt) = Runtime::shared() else { return };
    let (rows, cols) = (37usize, 53usize);
    let n = rows * cols;
    let shape = Shape::Mat(sym("rows"), sym("cols"));
    let spec = KernelSpec {
        name: "axpby",
        dims: vec!["rows", "cols"],
        bufs: vec![
            bp("x", DType::F32, shape, Access::Read),
            bp("y", DType::F32, shape, Access::ReadWrite),
            bp("z", DType::F32, shape, Access::Write),
        ],
        scalars: vec![sp("a"), sp("b")],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: sym("rows"),
            cols: sym("cols"),
            stores: vec![
                (
                    1,
                    Expr::fma(
                        Expr::param(0),
                        Expr::buf(0),
                        Expr::mul(Expr::param(1), Expr::buf(1)),
                    ),
                ),
                (
                    2,
                    Expr::sel(
                        Expr::IsDiag,
                        Expr::un(
                            UnOp::Rsqrt,
                            Expr::add(Expr::un(UnOp::Abs, Expr::buf(0)), Expr::c(1.0)),
                        ),
                        Expr::mul(Expr::buf(0), Expr::buf(0)),
                    ),
                ),
            ],
        },
    };
    let (x, y) = (rnd(n, 1), rnd(n, 2));
    let (a, b) = (0.75f32, -1.5f32);
    let (bx, by, bz) = (rt.buffer_with(&x), rt.buffer_with(&y), rt.buffer::<f32>(n));
    run(
        &spec,
        &[("rows", rows as u32), ("cols", cols as u32)],
        &[a, b],
        &[&bx, &by, &bz],
    )
    .unwrap();
    let wy: Vec<f64> = (0..n)
        .map(|i| f64::from(a) * f64::from(x[i]) + f64::from(b) * f64::from(y[i]))
        .collect();
    let wz: Vec<f64> = (0..n)
        .map(|i| {
            let v = f64::from(x[i]);
            if i / cols == i % cols {
                1.0 / (v.abs() + 1.0).sqrt()
            } else {
                v * v
            }
        })
        .collect();
    check("axpby.y", &out(&by, n), &wy);
    check("axpby.z", &out(&bz, n), &wz);
}

#[test]
fn row_reduce() {
    let Ok(rt) = Runtime::shared() else { return };
    let (rows, cols) = (9usize, 1000usize);
    let n = rows * cols;
    let shape = Shape::Mat(sym("rows"), sym("cols"));
    let red =
        |name, op, map_in: Expr, post: Vec<(usize, Expr)>, scalars: Vec<ScalarParam>| KernelSpec {
            name,
            dims: vec!["rows", "cols"],
            bufs: vec![
                bp("x", DType::F32, shape, Access::Read),
                bp("y", DType::F32, shape, Access::Write),
                bp("r", DType::F32, Shape::Vec(sym("rows")), Access::Write),
            ],
            scalars,
            schedule: TileSchedule::default(),
            pattern: Pattern::RowReduce {
                rows: sym("rows"),
                cols: sym("cols"),
                op,
                map_in,
                out_buf: 2,
                post,
            },
        };
    let env = [("rows", rows as u32), ("cols", cols as u32)];
    let x = rnd(n, 3);
    let row = |r: usize| x[r * cols..(r + 1) * cols].iter().map(|v| f64::from(*v));
    let bx = rt.buffer_with(&x);

    // rms_norm: y = x * rsqrt(mean(x^2) + eps).
    let (inv, eps) = (1.0 / cols as f32, 1e-5f32);
    let rms = red(
        "rms_norm",
        ReduceOp::Sum,
        Expr::mul(Expr::buf(0), Expr::buf(0)),
        vec![(
            1,
            Expr::mul(
                Expr::buf(0),
                Expr::un(
                    UnOp::Rsqrt,
                    Expr::fma(Expr::RedVal, Expr::param(0), Expr::param(1)),
                ),
            ),
        )],
        vec![sp("inv"), sp("eps")],
    );
    let (by, br) = (rt.buffer::<f32>(n), rt.buffer::<f32>(rows));
    run(&rms, &env, &[inv, eps], &[&bx, &by, &br]).unwrap();
    let ss: Vec<f64> = (0..rows).map(|r| row(r).map(|v| v * v).sum()).collect();
    let wy: Vec<f64> = (0..n)
        .map(|i| f64::from(x[i]) / (ss[i / cols] / cols as f64 + 1e-5).sqrt())
        .collect();
    check("rms.sum", &out(&br, rows), &ss);
    check("rms.y", &out(&by, n), &wy);

    // log-softmax: sum exp(x), then y = x - log(sum).
    let lse = red(
        "lse",
        ReduceOp::Sum,
        Expr::un(UnOp::Exp, Expr::buf(0)),
        vec![(
            1,
            Expr::sub(Expr::buf(0), Expr::un(UnOp::Log, Expr::RedVal)),
        )],
        vec![],
    );
    let (by, br) = (rt.buffer::<f32>(n), rt.buffer::<f32>(rows));
    run(&lse, &env, &[], &[&bx, &by, &br]).unwrap();
    let ls: Vec<f64> = (0..rows).map(|r| row(r).map(f64::exp).sum()).collect();
    let wy: Vec<f64> = (0..n)
        .map(|i| f64::from(x[i]) - ls[i / cols].ln())
        .collect();
    check("lse.sum", &out(&br, rows), &ls);
    check("lse.y", &out(&by, n), &wy);

    // row max.
    let mx = red("row_max", ReduceOp::Max, Expr::buf(0), vec![], vec![]);
    let br = rt.buffer::<f32>(rows);
    run(&mx, &env, &[], &[&bx, &by, &br]).unwrap();
    let wm: Vec<f64> = (0..rows).map(|r| row(r).fold(f64::MIN, f64::max)).collect();
    check("row_max", &out(&br, rows), &wm);
}

#[test]
fn gemm() {
    let Ok(rt) = Runtime::shared() else { return };
    let (m, n, k, bt) = (45usize, 70usize, 100usize, 3usize);
    let env = [
        ("m", m as u32),
        ("n", n as u32),
        ("k", k as u32),
        ("batch", bt as u32),
    ];
    let cases = [
        ("bgemm_nn", false, false, false, TileSchedule::default()),
        ("bgemm_nt", false, true, false, sched(16, 16, 8, 64)),
        ("bgemm_tn", true, false, true, sched(32, 32, 16, 128)),
        ("bgemm_tt", true, true, false, sched(24, 40, 12, 96)),
    ];
    for (name, ta, tb, accum, schedule) in cases {
        let spec = KernelSpec {
            name,
            dims: vec!["m", "n", "k", "batch"],
            bufs: vec![
                bp(
                    "a",
                    DType::F32,
                    Shape::BatchedMat(sym("batch"), sym("m"), sym("k")),
                    Access::Read,
                ),
                bp(
                    "b",
                    DType::F32,
                    Shape::BatchedMat(sym("batch"), sym("k"), sym("n")),
                    Access::Read,
                ),
                bp(
                    "c",
                    DType::F32,
                    Shape::BatchedMat(sym("batch"), sym("m"), sym("n")),
                    Access::ReadWrite,
                ),
            ],
            scalars: vec![sp("alpha")],
            schedule,
            pattern: Pattern::Gemm {
                m: sym("m"),
                n: sym("n"),
                k: sym("k"),
                batch: sym("batch"),
                trans_a: ta,
                trans_b: tb,
                accum,
                a_buf: 0,
                b_buf: 1,
                c_buf: 2,
                alpha_param: Some(0),
                epilogue: None,
            },
        };
        let (a, b, c0) = (rnd(bt * m * k, 4), rnd(bt * k * n, 5), rnd(bt * m * n, 6));
        let alpha = 0.5f32;
        let (ba, bb, bc) = (rt.buffer_with(&a), rt.buffer_with(&b), rt.buffer_with(&c0));
        run(&spec, &env, &[alpha], &[&ba, &bb, &bc]).unwrap();
        let mut want = vec![0.0f64; bt * m * n];
        for z in 0..bt {
            for i in 0..m {
                for j in 0..n {
                    let mut s = 0.0f64;
                    for p in 0..k {
                        let av = if ta {
                            a[z * m * k + p * m + i]
                        } else {
                            a[z * m * k + i * k + p]
                        };
                        let bv = if tb {
                            b[z * k * n + j * k + p]
                        } else {
                            b[z * k * n + p * n + j]
                        };
                        s += f64::from(av) * f64::from(bv);
                    }
                    let at = z * m * n + i * n + j;
                    want[at] = f64::from(alpha) * s + if accum { f64::from(c0[at]) } else { 0.0 };
                }
            }
        }
        check(name, &out(&bc, bt * m * n), &want);
    }
}

#[test]
fn lbl_accum() {
    let Ok(rt) = Runtime::shared() else { return };
    let (width, vocab, nrows) = (70usize, 50usize, 20usize);
    let toks = [3u32, 17, 5, 49, 0, 22, 31];
    let cnt = [3u32, 0, 5, 1, 4, 2, 6];
    let slots = toks.len();
    let off: Vec<u32> = cnt
        .iter()
        .scan(0, |a, c| {
            let o = *a;
            *a += c;
            Some(o)
        })
        .collect();
    let total: u32 = cnt.iter().sum();
    let rows: Vec<u32> = (0..total).map(|i| (i * 7 + 3) % nrows as u32).collect();
    let u32v = |name| bp(name, DType::U32, Shape::Vec(sym("slots")), Access::Read);
    let spec = KernelSpec {
        name: "lbl_accum",
        dims: vec!["slots", "width", "vocab"],
        bufs: vec![
            bp(
                "dst",
                DType::F32,
                Shape::Mat(sym("width"), sym("vocab")),
                Access::ReadWrite,
            ),
            u32v("uniq"),
            bp(
                "src",
                DType::F32,
                Shape::Mat(sym("slots"), sym("width")),
                Access::Read,
            ),
            u32v("off"),
            u32v("cnt"),
            u32v("rows"),
        ],
        scalars: vec![sp("scale")],
        schedule: sched(32, 32, 8, 64),
        pattern: Pattern::CsrAccum {
            slots: sym("slots"),
            width: sym("width"),
            vocab: sym("vocab"),
            dst_buf: 0,
            uniq_buf: 1,
            src_buf: 2,
            off_buf: 3,
            cnt_buf: 4,
            rows_buf: 5,
            scale_param: 0,
        },
    };
    let (dst0, src) = (rnd(width * vocab, 7), rnd(nrows * width, 8));
    let scale = -0.25f32;
    let bd = rt.buffer_with(&dst0);
    let (bu, bs) = (rt.buffer_with(&toks), rt.buffer_with(&src));
    let (bo, bc, br) = (
        rt.buffer_with(&off),
        rt.buffer_with(&cnt),
        rt.buffer_with(&rows),
    );
    let env = [
        ("slots", slots as u32),
        ("width", width as u32),
        ("vocab", vocab as u32),
    ];
    run(&spec, &env, &[scale], &[&bd, &bu, &bs, &bo, &bc, &br]).unwrap();
    let mut want: Vec<f64> = dst0.iter().map(|v| f64::from(*v)).collect();
    for s in 0..slots {
        for r in 0..width {
            let mut g = 0.0f64;
            for p in 0..cnt[s] as usize {
                g += f64::from(src[rows[off[s] as usize + p] as usize * width + r]);
            }
            want[r * vocab + toks[s] as usize] += f64::from(scale) * g;
        }
    }
    check("lbl_accum", &out(&bd, width * vocab), &want);
}

#[test]
fn flash_attn() {
    let Ok(rt) = Runtime::shared() else { return };
    let cases = [
        // (name, causal, heads, seq_q, seq_kv, head_dim, lit_dim, threads)
        (
            "flash_causal",
            true,
            2usize,
            70usize,
            70usize,
            150usize,
            false,
            32u32,
        ),
        ("flash_full", false, 3, 11, 45, 64, true, 128),
    ];
    for (name, causal, heads, sq, skv, hd, lit_dim, threads) in cases {
        let dim = if lit_dim {
            Dim::Lit(hd as u32)
        } else {
            sym("hd")
        };
        let qs = Shape::Mat(sym("sq"), dim);
        let ks = Shape::Mat(sym("skv"), dim);
        let spec = KernelSpec {
            name,
            dims: if lit_dim {
                vec!["sq", "skv", "heads"]
            } else {
                vec!["sq", "skv", "heads", "hd"]
            },
            bufs: vec![
                bp("q", DType::F32, qs, Access::Read),
                bp("k", DType::F32, ks, Access::Read),
                bp("v", DType::F32, ks, Access::Read),
                bp("o", DType::F32, qs, Access::Write),
            ],
            scalars: vec![],
            schedule: sched(32, 32, 8, threads),
            pattern: Pattern::FlashAttn {
                seq_q: sym("sq"),
                seq_kv: sym("skv"),
                heads: sym("heads"),
                head_dim: dim,
                causal,
                q_buf: 0,
                k_buf: 1,
                v_buf: 2,
                out_buf: 3,
            },
        };
        let (q, k, v) = (
            rnd(heads * sq * hd, 9),
            rnd(heads * skv * hd, 10),
            rnd(heads * skv * hd, 11),
        );
        let (bq, bk, bv, bo) = (
            rt.buffer_with(&q),
            rt.buffer_with(&k),
            rt.buffer_with(&v),
            rt.buffer::<f32>(heads * sq * hd),
        );
        let env = [
            ("sq", sq as u32),
            ("skv", skv as u32),
            ("heads", heads as u32),
            ("hd", hd as u32),
        ];
        run(&spec, &env, &[], &[&bq, &bk, &bv, &bo]).unwrap();
        let mut want = vec![0.0f64; heads * sq * hd];
        let scale = 1.0 / (hd as f64).sqrt();
        for h in 0..heads {
            for i in 0..sq {
                let jmax = if causal { skv.min(i + 1) } else { skv };
                let sc: Vec<f64> = (0..jmax)
                    .map(|j| {
                        (0..hd)
                            .map(|d| {
                                f64::from(q[(h * sq + i) * hd + d])
                                    * f64::from(k[(h * skv + j) * hd + d])
                            })
                            .sum::<f64>()
                            * scale
                    })
                    .collect();
                let mx = sc.iter().copied().fold(f64::MIN, f64::max);
                let ws: Vec<f64> = sc.iter().map(|s| (s - mx).exp()).collect();
                let l: f64 = ws.iter().sum();
                for d in 0..hd {
                    let acc: f64 = (0..jmax)
                        .map(|j| ws[j] * f64::from(v[(h * skv + j) * hd + d]))
                        .sum();
                    want[(h * sq + i) * hd + d] = acc / l;
                }
            }
        }
        check(name, &out(&bo, heads * sq * hd), &want);
    }
}

#[test]
fn program_text() {
    let spec = |name| KernelSpec {
        name,
        dims: vec![],
        bufs: vec![bp(
            "x",
            DType::F16,
            Shape::Vec(Dim::Lit(4)),
            Access::ReadWrite,
        )],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: Dim::Lit(1),
            cols: Dim::Lit(4),
            stores: vec![(0, Expr::un(UnOp::Tanh, Expr::buf(0)))],
        },
    };
    let prog = Program::new("p")
        .with_kernel(spec("k0"))
        .with_kernel(spec("k1"));
    let src = emit_program(&prog).unwrap();
    assert_eq!(src.matches("#include <metal_stdlib>").count(), 1);
    assert!(src.contains("kernel void k0") && src.contains("kernel void k1"));
    if let Ok(rt) = Runtime::shared() {
        let (_, st) = compile_audited(&rt, &src, &[], "p", "k1", PipeSpec::default()).unwrap();
        assert_eq!((st.spill_bytes, st.fp_atomics), (0, 0));
    }
}

#[test]
fn rms_broadcast() {
    let Ok(rt) = Runtime::shared() else { return };
    let spec = ops::rms_norm();
    let (m, n) = (13usize, 317usize);
    let env = [("m", m as u32), ("n", n as u32)];
    let (x, w) = (rnd(m * n, 101), rnd(n, 102));
    let scalars = [1.0 / n as f32, 1e-5f32];
    let mut cpu = vec![x.clone(), w.clone(), vec![0.0; m], vec![0.0; m * n]];
    let u32s = vec![Vec::new(); 4];
    eval_kernel(&spec, &env, &scalars, &mut cpu, &u32s).unwrap();

    let (bx, bw) = (rt.buffer_with(&x), rt.buffer_with(&w));
    let (bss, by) = (rt.buffer::<f32>(m), rt.buffer::<f32>(m * n));
    run(&spec, &env, &scalars, &[&bx, &bw, &bss, &by]).unwrap();
    check_f32("rms_norm.ss", &out(&bss, m), &cpu[2]);
    check_f32("rms_norm.y", &out(&by, m * n), &cpu[3]);
}

#[test]
fn lse_broadcast() {
    let Ok(rt) = Runtime::shared() else { return };
    let max_spec = ops::lse_max();
    let row_spec = ops::lse_row();
    let (m, n) = (17usize, 403usize);
    let env = [("m", m as u32), ("n", n as u32)];
    let x: Vec<f32> = rnd(m * n, 201).into_iter().map(|v| v * 3.0).collect();

    let mut cpu_max = vec![x.clone(), vec![0.0; m]];
    eval_kernel(&max_spec, &env, &[], &mut cpu_max, &vec![Vec::new(); 2]).unwrap();
    let mut cpu_row = vec![x.clone(), cpu_max[1].clone(), vec![0.0; m], vec![0.0; m]];
    eval_kernel(&row_spec, &env, &[], &mut cpu_row, &vec![Vec::new(); 4]).unwrap();

    let bx = rt.buffer_with(&x);
    let (browmax, bsum, blse) = (
        rt.buffer::<f32>(m),
        rt.buffer::<f32>(m),
        rt.buffer::<f32>(m),
    );
    run(&max_spec, &env, &[], &[&bx, &browmax]).unwrap();
    check_f32("lse_max.rowmax", &out(&browmax, m), &cpu_max[1]);

    run(&row_spec, &env, &[], &[&bx, &browmax, &bsum, &blse]).unwrap();
    check_f32("lse_row.sum", &out(&bsum, m), &cpu_row[2]);
    check_f32("lse_row.lse", &out(&blse, m), &cpu_row[3]);
}

#[test]
fn map_broadcast() {
    let Ok(rt) = Runtime::shared() else { return };
    let (m, n) = (23usize, 41usize);
    let env = [("m", m as u32), ("n", n as u32)];
    let spec = KernelSpec {
        name: "map_mixed_bcast",
        dims: vec!["m", "n"],
        bufs: vec![
            bp(
                "x",
                DType::F32,
                Shape::Mat(sym("m"), sym("n")),
                Access::Read,
            ),
            bp("col_bias", DType::F32, Shape::Vec(sym("n")), Access::Read),
            bp("row_scale", DType::F32, Shape::Vec(sym("m")), Access::Read),
            bp("shift", DType::F32, Shape::Scalar, Access::Read),
            bp(
                "out",
                DType::F32,
                Shape::Mat(sym("m"), sym("n")),
                Access::Write,
            ),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: sym("m"),
            cols: sym("n"),
            stores: vec![(
                4,
                Expr::fma(
                    Expr::mat(2),
                    Expr::add(Expr::mat(0), Expr::mat(1)),
                    Expr::mat(3),
                ),
            )],
        },
    };
    let (x, col_bias, row_scale) = (rnd(m * n, 301), rnd(n, 302), rnd(m, 303));
    let shift = vec![0.375f32];
    let mut cpu = vec![
        x.clone(),
        col_bias.clone(),
        row_scale.clone(),
        shift.clone(),
        vec![0.0; m * n],
    ];
    eval_kernel(&spec, &env, &[], &mut cpu, &vec![Vec::new(); 5]).unwrap();

    let (bx, bc, br, bs, bo) = (
        rt.buffer_with(&x),
        rt.buffer_with(&col_bias),
        rt.buffer_with(&row_scale),
        rt.buffer_with(&shift),
        rt.buffer::<f32>(m * n),
    );
    run(&spec, &env, &[], &[&bx, &bc, &br, &bs, &bo]).unwrap();
    check_f32("map_mixed_bcast", &out(&bo, m * n), &cpu[4]);
}

/// Pre-warmed steady-state Metal 4 GEMM throughput A/B benchmark on the live
/// GPU.
#[test]
#[ignore = "Manual live-GPU GEMM throughput benchmark; run with -- --ignored --nocapture"]
fn gemm_bench() {
    use crate::autotune::ir_metal::encode_f16;
    let Ok(rt) = Runtime::shared() else { return };
    let tops = |bm: u32, bn: u32, bk: u32, sg: u32, relax: bool, sw: u32| TileSchedule {
        bk,
        swizzle_log: sw,
        ..TileSchedule::metal4_tops(bm, bn, sg, relax)
    };
    let scheds = [
        // Dynamic-K baseline (bk=0) vs static BK=32 / BK=64 across M4 tile
        // shapes.
        tops(32, 32, 0, 4, false, 2),
        tops(32, 32, 32, 4, false, 2),
        tops(32, 64, 0, 4, false, 2),
        tops(32, 64, 32, 4, false, 2),
        tops(32, 64, 64, 4, false, 2),
        tops(64, 64, 0, 8, false, 2),
        tops(64, 64, 32, 8, false, 2),
        tops(64, 64, 64, 8, false, 2),
        tops(64, 128, 0, 8, false, 2),
        tops(64, 128, 32, 8, false, 2),
        tops(64, 128, 64, 8, false, 2),
        tops(128, 64, 0, 8, false, 2),
        tops(128, 64, 32, 8, false, 2),
        tops(128, 64, 64, 8, false, 2),
    ];
    for (m, bt, in_dt, out_dt, tb, iters) in [
        (1024usize, 1usize, DType::F16, DType::F32, false, 25usize),
        (1024, 1, DType::F16, DType::F16, false, 25),
        (2048, 1, DType::F16, DType::F32, false, 10),
        (2048, 1, DType::F16, DType::F32, true, 10),
        (2048, 1, DType::F16, DType::F16, false, 10),
        (2048, 1, DType::F16, DType::F16, true, 10),
    ] {
        let (n, k) = (m, m);
        let env = [
            ("m", m as u32),
            ("n", n as u32),
            ("k", k as u32),
            ("batch", bt as u32),
        ];
        let (a, b) = (rnd(bt * m * k, 4), rnd(bt * k * n, 5));
        let a16: Vec<u16> = a.iter().map(|&v| encode_f16(v * 0.25)).collect();
        let b16: Vec<u16> = b.iter().map(|&v| encode_f16(v * 0.25)).collect();
        let (ba, bb) = (rt.buffer_with(&a16), rt.buffer_with(&b16));
        let bc = match out_dt {
            DType::F16 => rt.buffer::<u16>(bt * m * n),
            _ => rt.buffer::<f32>(bt * m * n),
        };
        for schedule in scheds {
            let spec = KernelSpec {
                name: "gemm_bench",
                dims: vec!["m", "n", "k", "batch"],
                bufs: vec![
                    bp(
                        "a",
                        in_dt,
                        Shape::BatchedMat(sym("batch"), sym("m"), sym("k")),
                        Access::Read,
                    ),
                    bp(
                        "b",
                        in_dt,
                        Shape::BatchedMat(sym("batch"), sym("k"), sym("n")),
                        Access::Read,
                    ),
                    bp(
                        "c",
                        out_dt,
                        Shape::BatchedMat(sym("batch"), sym("m"), sym("n")),
                        Access::Write,
                    ),
                ],
                scalars: vec![],
                schedule,
                pattern: Pattern::Gemm {
                    m: sym("m"),
                    n: sym("n"),
                    k: sym("k"),
                    batch: sym("batch"),
                    trans_a: false,
                    trans_b: tb,
                    accum: false,
                    a_buf: 0,
                    b_buf: 1,
                    c_buf: 2,
                    alpha_param: None,
                    epilogue: None,
                },
            };
            spec.validate().unwrap();
            let src = emit_metal(&spec).unwrap();
            let (pipe, st) =
                compile_audited(&rt, &src, &[], spec.name, spec.name, PipeSpec::default())
                    .unwrap_or_else(|e| panic!("{e:?}\n{src}"));
            assert_eq!((st.spill_bytes, st.fp_atomics, st.smem), (0, 0, 0));
            let l = launch(&spec, &env).unwrap();
            let words = arg_words(&spec, &env, &[]).unwrap();
            let go = |reps: usize| {
                let cmd = rt.queue.new_command_buffer();
                let enc = cmd.new_compute_command_encoder();
                enc.set_compute_pipeline_state(&pipe);
                for (i, x) in [&ba, &bb, &bc].iter().enumerate() {
                    enc.set_buffer(i as u64, Some(x), 0);
                }
                enc.set_bytes(3, (words.len() * 4) as u64, words.as_ptr().cast());
                for _ in 0..reps {
                    enc.dispatch_thread_groups(
                        MTLSize {
                            width: u64::from(l.groups[0]),
                            height: u64::from(l.groups[1]),
                            depth: u64::from(l.groups[2]),
                        },
                        MTLSize {
                            width: u64::from(l.threads),
                            height: 1,
                            depth: 1,
                        },
                    );
                }
                enc.end_encoding();
                let t = std::time::Instant::now();
                cmd.commit();
                cmd.wait_until_completed();
                t.elapsed().as_secs_f64()
            };
            go(5);
            let mut runs = [go(iters), go(iters), go(iters)];
            runs.sort_by(f64::total_cmp);
            let s = runs[1];
            let ms = s * 1e3 / iters as f64;
            let tf = 2.0 * (bt * m * n * k) as f64 / (ms * 1e-3) / 1e12;
            eprintln!(
                "gemm_bench {in_dt:?}->{out_dt:?} tb={tb} m=n=k={m} bm={} bn={} bk={} sg={} r={} sw={}: {ms:.3} ms {tf:.2} TFLOP/s regs={} smem={}B spill=0B atomics=0",
                schedule.bm,
                schedule.bn,
                schedule.bk,
                schedule.sg,
                u8::from(schedule.relax_fp),
                schedule.swizzle_log,
                st.regs,
                st.smem,
            );
        }
    }
}

#[test]
fn tops_gemm() {
    use crate::autotune::ir_metal::{decode_f16, encode_f16};
    let Ok(rt) = Runtime::shared() else { return };
    let (m, n, k, bt) = (67usize, 99usize, 80usize, 2usize);
    let env = [
        ("batch", bt as u32),
        ("m", m as u32),
        ("n", n as u32),
        ("k", k as u32),
    ];
    let raw_a: Vec<f32> = rnd(bt * m * k, 41)
        .into_iter()
        .map(|v| decode_f16(encode_f16(v * 0.5)))
        .collect();
    let raw_b: Vec<f32> = rnd(bt * k * n, 42)
        .into_iter()
        .map(|v| decode_f16(encode_f16(v * 0.5)))
        .collect();
    let raw_c: Vec<f32> = rnd(bt * m * n, 43);
    let a16: Vec<u16> = raw_a.iter().map(|&v| encode_f16(v)).collect();
    let b16: Vec<u16> = raw_b.iter().map(|&v| encode_f16(v)).collect();
    let (ba, bb) = (rt.buffer_with(&a16), rt.buffer_with(&b16));

    for (ta, tb, accum, with_alpha) in [
        (false, false, false, false),
        (false, true, false, false),
        (true, false, false, false),
        (true, true, false, false),
        (false, true, true, false),
        (false, false, false, true),
    ] {
        let mut spec = ops::bgemm(ta, tb, accum, TileSchedule::metal4_tops(32, 64, 4, false));
        spec.bufs[0].dtype = DType::F16;
        spec.bufs[1].dtype = DType::F16;
        if !with_alpha {
            spec.scalars.clear();
            if let Pattern::Gemm { alpha_param, .. } = &mut spec.pattern {
                *alpha_param = None;
            }
        }
        let scalars: &[f32] = if with_alpha { &[0.75] } else { &[] };
        let mut cpu = vec![raw_a.clone(), raw_b.clone(), raw_c.clone()];
        eval_kernel(&spec, &env, scalars, &mut cpu, &vec![Vec::new(); 3]).unwrap();

        let bc = rt.buffer_with(&raw_c);
        let st = run(&spec, &env, scalars, &[&ba, &bb, &bc]).unwrap();
        assert_eq!(
            st.smem, 0,
            "{}: expected 0 B TGEM for Metal 4 matmul2d",
            spec.name
        );
        let got = out(&bc, bt * m * n);
        let mut worst = 0.0f64;
        for (g, w) in got.iter().zip(&cpu[2]) {
            worst = worst.max((f64::from(*g) - f64::from(*w)).abs() / (1.0 + f64::from(*w).abs()));
        }
        assert!(
            worst < 5e-3,
            "tops_gemm ta={ta} tb={tb} acc={accum} alpha={with_alpha}: err={worst}"
        );
    }

    // F16 -> F16 parity (bk=0 and bk=32), K < bk (k=12), and non-16 tail
    // (k=75).
    for (mk, nk, kk, bk, out_dt, tol) in [
        (67usize, 99usize, 80usize, 0u32, DType::F16, 1e-2),
        (67, 99, 80, 32, DType::F16, 1e-2),
        (64, 64, 12, 32, DType::F32, 5e-3),
        (64, 128, 75, 32, DType::F32, 5e-3),
        (128, 64, 75, 64, DType::F16, 1e-2),
    ] {
        let env_k = [
            ("batch", bt as u32),
            ("m", mk as u32),
            ("n", nk as u32),
            ("k", kk as u32),
        ];
        let ra: Vec<f32> = rnd(bt * mk * kk, 44)
            .into_iter()
            .map(|v| decode_f16(encode_f16(v * 0.25)))
            .collect();
        let rb: Vec<f32> = rnd(bt * kk * nk, 45)
            .into_iter()
            .map(|v| decode_f16(encode_f16(v * 0.25)))
            .collect();
        let a16k: Vec<u16> = ra.iter().map(|&v| encode_f16(v)).collect();
        let b16k: Vec<u16> = rb.iter().map(|&v| encode_f16(v)).collect();
        let (bak, bbk) = (rt.buffer_with(&a16k), rt.buffer_with(&b16k));
        let sched_k = TileSchedule {
            bk,
            ..TileSchedule::metal4_tops(64, 64, 8, false)
        };
        let mut spec = ops::bgemm(false, false, false, sched_k);
        spec.bufs[0].dtype = DType::F16;
        spec.bufs[1].dtype = DType::F16;
        spec.bufs[2].dtype = out_dt;
        spec.scalars.clear();
        if let Pattern::Gemm { alpha_param, .. } = &mut spec.pattern {
            *alpha_param = None;
        }
        let mut cpu = vec![ra, rb, vec![0.0; bt * mk * nk]];
        eval_kernel(&spec, &env_k, &[], &mut cpu, &vec![Vec::new(); 3]).unwrap();
        let bck = match out_dt {
            DType::F16 => rt.buffer::<u16>(bt * mk * nk),
            _ => rt.buffer::<f32>(bt * mk * nk),
        };
        let st = run(&spec, &env_k, &[], &[&bak, &bbk, &bck]).unwrap();
        assert_eq!(st.smem, 0);
        let got: Vec<f32> = match out_dt {
            DType::F16 => buffer_slice::<u16>(&bck, bt * mk * nk)
                .unwrap()
                .iter()
                .map(|&v| decode_f16(v))
                .collect(),
            _ => out(&bck, bt * mk * nk),
        };
        let mut worst = 0.0f64;
        for (g, w) in got.iter().zip(&cpu[2]) {
            worst = worst.max((f64::from(*g) - f64::from(*w)).abs() / (1.0 + f64::from(*w).abs()));
        }
        assert!(
            worst < tol,
            "tops_gemm {out_dt:?} m={mk} n={nk} k={kk} bk={bk}: err={worst}"
        );
    }
}

#[test]
fn vec_heads() {
    let Ok(rt) = Runtime::shared() else { return };
    let (m, n) = (31usize, 67usize);
    let env = [("m", m as u32), ("n", n as u32)];

    let g = ops::gaussian_nll();
    let (mu, lv, tgt) = (rnd(m * n, 51), rnd(m * n, 52), rnd(m * n, 53));
    let mut cpu = vec![mu.clone(), lv.clone(), tgt.clone(), vec![0.0; m * n]];
    eval_kernel(&g, &env, &[1e-4], &mut cpu, &vec![Vec::new(); 4]).unwrap();
    let (b0, b1, b2, b3) = (
        rt.buffer_with(&mu),
        rt.buffer_with(&lv),
        rt.buffer_with(&tgt),
        rt.buffer::<f32>(m * n),
    );
    run(&g, &env, &[1e-4], &[&b0, &b1, &b2, &b3]).unwrap();
    check_f32("gaussian_nll", &out(&b3, m * n), &cpu[3]);

    let p = ops::pinball_loss();
    let q: Vec<f32> = (0..n).map(|i| (i as f32 + 0.5) / n as f32).collect();
    let mut cpu_p = vec![mu.clone(), tgt.clone(), q.clone(), vec![0.0; m * n]];
    eval_kernel(&p, &env, &[], &mut cpu_p, &vec![Vec::new(); 4]).unwrap();
    let (bq, bo) = (rt.buffer_with(&q), rt.buffer::<f32>(m * n));
    run(&p, &env, &[], &[&b0, &b2, &bq, &bo]).unwrap();
    check_f32("pinball_loss", &out(&bo, m * n), &cpu_p[3]);

    let h = ops::huber_loss();
    let mut cpu_h = vec![mu.clone(), tgt.clone(), vec![0.0; m * n]];
    eval_kernel(&h, &env, &[0.5], &mut cpu_h, &vec![Vec::new(); 3]).unwrap();
    let bh = rt.buffer::<f32>(m * n);
    run(&h, &env, &[0.5], &[&b0, &b2, &bh]).unwrap();
    check_f32("huber_loss", &out(&bh, m * n), &cpu_h[2]);
}

#[test]
fn ragged_gemm() {
    let Ok(rt) = Runtime::shared() else { return };
    // 5 experts with unbalanced loads including an empty expert (expert 2 = 0
    // tokens).
    let (experts, rows, n, k) = (5usize, 48usize, 40usize, 32usize);
    let off: Vec<u32> = vec![0, 17, 50, 50, 53, 89];
    let tokens = *off.last().unwrap() as usize;
    let tok: Vec<u32> = (0..tokens).map(|p| ((p * 7 + 3) % rows) as u32).collect();
    let env = [
        ("experts", experts as u32),
        ("experts_p1", (experts + 1) as u32),
        ("rows", rows as u32),
        ("tokens", tokens as u32),
        ("n", n as u32),
        ("k", k as u32),
    ];
    let a = rnd(rows * k, 61);
    let b = rnd(experts * k * n, 62);
    let c0 = rnd(tokens * n, 63);
    let (ba, bb, boff, btok) = (
        rt.buffer_with(&a),
        rt.buffer_with(&b),
        rt.buffer_with(&off),
        rt.buffer_with(&tok),
    );

    for (tb, accum) in [(false, false), (true, false), (true, true)] {
        let spec = ops::ragged_gemm(tb, accum, sched(32, 32, 16, 128));
        let mut cpu = vec![a.clone(), b.clone(), c0.clone(), vec![], vec![]];
        let u32s = vec![vec![], vec![], vec![], off.clone(), tok.clone()];
        eval_kernel(&spec, &env, &[0.8], &mut cpu, &u32s).unwrap();

        let bc = rt.buffer_with(&c0);
        run(&spec, &env, &[0.8], &[&ba, &bb, &bc, &boff, &btok]).unwrap();
        check_f32(spec.name, &out(&bc, tokens * n), &cpu[2]);
    }
}

#[test]
fn sparse_attn() {
    let Ok(rt) = Runtime::shared() else { return };
    let (heads, kv_heads, sq, sk, d, bs, sel_k) =
        (8usize, 2usize, 32usize, 64usize, 64usize, 16usize, 3usize);
    let q_blocks = sq.div_ceil(bs);
    let env = [
        ("heads", heads as u32),
        ("kv_heads", kv_heads as u32),
        ("seq_q", sq as u32),
        ("seq_kv", sk as u32),
        ("head_dim", d as u32),
        ("block_size", bs as u32),
        ("sel_k", sel_k as u32),
        ("q_blocks", q_blocks as u32),
    ];
    let q = rnd(heads * sq * d, 71);
    let k = rnd(kv_heads * sk * d, 72);
    let v = rnd(kv_heads * sk * d, 73);
    // Block 0 selects [0, 2, 3]; block 1 selects [0, 1, 3].
    let sel: Vec<u32> = vec![0, 2, 3, 0, 1, 3];
    let cnt: Vec<u32> = vec![2, 3];
    let scale = 1.0 / (d as f32).sqrt();
    let (bq, bk, bv, bsel, bcnt) = (
        rt.buffer_with(&q),
        rt.buffer_with(&k),
        rt.buffer_with(&v),
        rt.buffer_with(&sel),
        rt.buffer_with(&cnt),
    );

    for causal in [false, true] {
        let spec = ops::sparse_attn(causal, sched(32, 32, 32, 64));
        let mut cpu = vec![
            q.clone(),
            k.clone(),
            v.clone(),
            vec![],
            vec![],
            vec![0.0; heads * sq * d],
        ];
        let u32s = vec![vec![], vec![], vec![], sel.clone(), cnt.clone(), vec![]];
        eval_kernel(&spec, &env, &[scale], &mut cpu, &u32s).unwrap();

        let bo = rt.buffer::<f32>(heads * sq * d);
        run(&spec, &env, &[scale], &[&bq, &bk, &bv, &bsel, &bcnt, &bo]).unwrap();
        let got = out(&bo, heads * sq * d);
        let mut worst = 0.0f64;
        for (g, w) in got.iter().zip(&cpu[5]) {
            worst = worst.max((f64::from(*g) - f64::from(*w)).abs() / (1.0 + f64::from(*w).abs()));
        }
        eprintln!("sparse_attn causal={causal}: max err = {worst:.3e}");
        assert!(worst < 5e-4, "sparse_attn causal={causal}: err={worst}");
    }
}

#[test]
fn tune_gemm() {
    use crate::autotune::{BenchConfig, ContextTuner, IrMetalTarget, Tunable, TuneCache};
    use crate::config::turbo_enn;
    use crate::hash::AffineKey;
    use crate::optimizer_config::CandidateSampler;
    use crate::semantics::autotune::ShapeContext;
    use crate::strategy::Strategy;

    let Ok(_) = Runtime::shared() else { return };
    let (m, n, k, bt) = (256usize, 256usize, 256usize, 2usize);
    let env = vec![
        ("batch", bt as u32),
        ("m", m as u32),
        ("n", n as u32),
        ("k", k as u32),
    ];
    let mut spec = ops::bgemm(false, true, false, TileSchedule::default());
    spec.bufs[0].dtype = DType::F16;
    spec.bufs[1].dtype = DType::F16;
    spec.scalars.clear();
    if let Pattern::Gemm { alpha_param, .. } = &mut spec.pattern {
        *alpha_param = None;
    }
    let a = rnd(bt * m * k, 81);
    let b = rnd(bt * k * n, 82);
    let c = vec![0.0f32; bt * m * n];
    let ctx = ShapeContext::new(m as u64, n as u64, bt as u64, k as u64);
    let bench = BenchConfig {
        warmup: 1,
        pairs: 2,
        iters: 2,
        ..BenchConfig::default()
    };

    // Run BAUX RAASP + TuRBO-ENN over IrScheduleSpace on live Apple M4!
    let mut raasp_cfg = turbo_enn();
    raasp_cfg.candidates.candidate_rv = CandidateSampler::RAASP;
    let target = IrMetalTarget::new(spec, env, vec![], vec![a, b, c], vec![vec![]; 3], 4).unwrap();
    let tuner = ContextTuner::new(target, TuneCache::memory(), bench)
        .with_optimizer(raasp_cfg, Strategy::turbo())
        .with_key(AffineKey::new(0x2026_1201));
    let (tuner, rep) = tuner.tune(ctx, 10).unwrap();
    assert_eq!(rep.stats.spill_bytes, 0);
    assert_eq!(rep.stats.fp_atomics, 0);
    let tf = (4.0 * 2.0 * (bt * m * n * k) as f64) / rep.sample.p50_ns / 1e3;
    eprintln!(
        "IR_AUTOTUNE_M4 winner={} p50={:.1}us p99={:.1}us eff={:.1}% tf={:.2}T regs={} smem={}B trials={} promos={} rejects={}",
        tuner.target().tag(rep.winner),
        rep.sample.p50_ns / 1e3,
        rep.sample.p99_ns / 1e3,
        rep.eff * 100.0,
        tf,
        rep.stats.regs,
        rep.stats.smem,
        rep.trials,
        rep.promotions,
        rep.rejects,
    );
}

#[test]
fn gather_op() {
    let Ok(rt) = Runtime::shared() else { return };
    let (rows, dim, vocab) = (37usize, 48usize, 64usize);
    let env = [
        ("rows", rows as u32),
        ("dim", dim as u32),
        ("vocab", vocab as u32),
    ];
    let spec = ops::embed_gather();
    let table = rnd(vocab * dim, 91);
    let ids: Vec<u32> = (0..rows).map(|i| ((i * 13 + 5) % vocab) as u32).collect();
    let mut cpu = vec![table.clone(), Vec::new(), vec![0.0; rows * dim]];
    let u32s = vec![Vec::new(), ids.clone(), Vec::new()];
    eval_kernel(&spec, &env, &[], &mut cpu, &u32s).unwrap();

    let (bt, bi, bo) = (
        rt.buffer_with(&table),
        rt.buffer_with(&ids),
        rt.buffer::<f32>(rows * dim),
    );
    run(&spec, &env, &[], &[&bt, &bi, &bo]).unwrap();
    check_f32("embed_gather", &out(&bo, rows * dim), &cpu[2]);
}

#[test]
fn gemm_fused() {
    let Ok(rt) = Runtime::shared() else { return };
    let (bt, m, n, k) = (2usize, 45usize, 70usize, 64usize);
    let env = [
        ("batch", bt as u32),
        ("m", m as u32),
        ("n", n as u32),
        ("k", k as u32),
    ];
    let (a, b, bias) = (rnd(bt * m * k, 92), rnd(bt * k * n, 93), rnd(n, 94));
    let scale = 0.75f32;
    let (ba, bb, bbias) = (
        rt.buffer_with(&a),
        rt.buffer_with(&b),
        rt.buffer_with(&bias),
    );

    // 1. Metal 4 matmul2d path: scalar register epilogue max(acc * scale, 0).
    let mut tops_spec = ops::gemm_epilogue(TileSchedule::metal4_tops(32, 64, 4, false));
    if let Pattern::Gemm { epilogue, .. } = &mut tops_spec.pattern {
        *epilogue = Some(Expr::max(
            Expr::mul(Expr::acc(), Expr::param(0)),
            Expr::c(0.0),
        ));
    }
    let mut cpu_tops = vec![a.clone(), b.clone(), bias.clone(), vec![0.0; bt * m * n]];
    eval_kernel(&tops_spec, &env, &[scale], &mut cpu_tops, &vec![vec![]; 4]).unwrap();
    let bc_tops = rt.buffer::<f32>(bt * m * n);
    let st = run(&tops_spec, &env, &[scale], &[&ba, &bb, &bbias, &bc_tops]).unwrap();
    assert_eq!(st.smem, 0, "gemm_fused matmul2d must use 0 B TGEM");
    let got_tops = out(&bc_tops, bt * m * n);
    let mut worst_tops = 0.0f64;
    for (g, w) in got_tops.iter().zip(&cpu_tops[3]) {
        worst_tops =
            worst_tops.max((f64::from(*g) - f64::from(*w)).abs() / (1.0 + f64::from(*w).abs()));
    }
    assert!(worst_tops < 1e-4, "gemm_fused matmul2d err={worst_tops}");

    // 2. simdgroup path: residual bias add + scale + ReLU epilogue.
    let sg_spec = ops::gemm_epilogue(sched(32, 64, 32, 128));
    let mut cpu_sg = vec![a, b, bias, vec![0.0; bt * m * n]];
    eval_kernel(&sg_spec, &env, &[scale], &mut cpu_sg, &vec![vec![]; 4]).unwrap();
    let bc_sg = rt.buffer::<f32>(bt * m * n);
    run(&sg_spec, &env, &[scale], &[&ba, &bb, &bbias, &bc_sg]).unwrap();
    let got_sg = out(&bc_sg, bt * m * n);
    let mut worst_sg = 0.0f64;
    for (g, w) in got_sg.iter().zip(&cpu_sg[3]) {
        worst_sg =
            worst_sg.max((f64::from(*g) - f64::from(*w)).abs() / (1.0 + f64::from(*w).abs()));
    }
    assert!(worst_sg < 1e-4, "gemm_fused simdgroup err={worst_sg}");
}

#[test]
fn axis_reduce() {
    let Ok(rt) = Runtime::shared() else { return };
    let (outer, reduce, inner) = (5usize, 317usize, 7usize);
    let env = [
        ("outer", outer as u32),
        ("reduce", reduce as u32),
        ("inner", inner as u32),
    ];
    let spec = ops::axis_stats();
    let x = rnd(outer * reduce * inner, 95);
    let mut cpu = vec![
        x.clone(),
        vec![0.0; outer * inner],
        vec![0.0; outer * inner],
    ];
    eval_kernel(&spec, &env, &[], &mut cpu, &vec![vec![]; 3]).unwrap();

    let (bx, bsum, bsq) = (
        rt.buffer_with(&x),
        rt.buffer::<f32>(outer * inner),
        rt.buffer::<f32>(outer * inner),
    );
    run(&spec, &env, &[], &[&bx, &bsum, &bsq]).unwrap();
    check_f32("axis_stats.sum", &out(&bsum, outer * inner), &cpu[1]);
    check_f32("axis_stats.sq", &out(&bsq, outer * inner), &cpu[2]);
}

#[test]
fn attn_pull() {
    let Ok(rt) = Runtime::shared() else { return };
    let (heads, kv_heads, sq, sk, d, bs, sel_k) =
        (8usize, 2usize, 32usize, 64usize, 64usize, 16usize, 3usize);
    let q_blocks = sq.div_ceil(bs);
    let env = [
        ("heads", heads as u32),
        ("kv_heads", kv_heads as u32),
        ("seq_q", sq as u32),
        ("seq_kv", sk as u32),
        ("head_dim", d as u32),
        ("block_size", bs as u32),
        ("sel_k", sel_k as u32),
        ("q_blocks", q_blocks as u32),
    ];
    let q = rnd(heads * sq * d, 96);
    let k = rnd(kv_heads * sk * d, 97);
    let v = rnd(kv_heads * sk * d, 98);
    let d_out = rnd(heads * sq * d, 99);
    let sel: Vec<u32> = vec![0, 2, 3, 0, 1, 3];
    let cnt: Vec<u32> = vec![2, 3];
    let scale = 1.0 / (d as f32).sqrt();
    let (bq, bk, bv, bdo, bsel, bcnt) = (
        rt.buffer_with(&q),
        rt.buffer_with(&k),
        rt.buffer_with(&v),
        rt.buffer_with(&d_out),
        rt.buffer_with(&sel),
        rt.buffer_with(&cnt),
    );

    for causal in [false, true] {
        let spec = ops::sparse_pull(causal, sched(32, 32, 32, 64));
        let mut cpu = vec![
            q.clone(),
            k.clone(),
            v.clone(),
            d_out.clone(),
            vec![],
            vec![],
            vec![0.0; heads * sq * d],
            vec![0.0; kv_heads * sk * d],
            vec![0.0; kv_heads * sk * d],
        ];
        let u32s = vec![
            vec![],
            vec![],
            vec![],
            vec![],
            sel.clone(),
            cnt.clone(),
            vec![],
            vec![],
            vec![],
        ];
        eval_kernel(&spec, &env, &[scale], &mut cpu, &u32s).unwrap();

        let (bdq, bdk, bdv) = (
            rt.buffer::<f32>(heads * sq * d),
            rt.buffer::<f32>(kv_heads * sk * d),
            rt.buffer::<f32>(kv_heads * sk * d),
        );
        run(
            &spec,
            &env,
            &[scale],
            &[&bq, &bk, &bv, &bdo, &bsel, &bcnt, &bdq, &bdk, &bdv],
        )
        .unwrap();
        for (label, got, want) in [
            ("dq", out(&bdq, heads * sq * d), &cpu[6]),
            ("dk", out(&bdk, kv_heads * sk * d), &cpu[7]),
            ("dv", out(&bdv, kv_heads * sk * d), &cpu[8]),
        ] {
            let mut worst = 0.0f64;
            for (g, w) in got.iter().zip(want) {
                worst =
                    worst.max((f64::from(*g) - f64::from(*w)).abs() / (1.0 + f64::from(*w).abs()));
            }
            eprintln!("attn_pull causal={causal} {label}: max err = {worst:.3e}");
            assert!(
                worst < 1e-4,
                "attn_pull causal={causal} {label}: err={worst}"
            );
        }

        // Verify `sparse_lse` + `flash_dot` + `sparse_bwd` against CPU.
        let slse = ops::sparse_lse(causal, sched(32, 32, 32, 64));
        let mut cpu_lse = vec![
            q.clone(),
            k.clone(),
            v.clone(),
            vec![],
            vec![],
            vec![0.0; heads * sq * d],
            vec![0.0; heads * sq],
        ];
        let u_lse = vec![
            vec![],
            vec![],
            vec![],
            sel.clone(),
            cnt.clone(),
            vec![],
            vec![],
        ];
        eval_kernel(&slse, &env, &[scale], &mut cpu_lse, &u_lse).unwrap();
        let (bo, blse) = (
            rt.buffer::<f32>(heads * sq * d),
            rt.buffer::<f32>(heads * sq),
        );
        run(
            &slse,
            &env,
            &[scale],
            &[&bq, &bk, &bv, &bsel, &bcnt, &bo, &blse],
        )
        .unwrap();
        check_f32(
            &format!("sparse_lse_c{causal}"),
            &out(&blse, heads * sq),
            &cpu_lse[6],
        );
        let bdot = rt.buffer::<f32>(heads * sq);
        run(
            &ops::flash_dot(),
            &[("ht", (heads * sq) as u32), ("hd", d as u32)],
            &[],
            &[&bo, &bdo, &bdot],
        )
        .unwrap();
        let sbwd = ops::sparse_bwd(causal, sched(32, 32, 32, 64));
        let (bdq2, bdk2, bdv2) = (
            rt.buffer::<f32>(heads * sq * d),
            rt.buffer::<f32>(kv_heads * sk * d),
            rt.buffer::<f32>(kv_heads * sk * d),
        );
        run(
            &sbwd,
            &env,
            &[scale],
            &[
                &bq, &bk, &bv, &bdo, &bsel, &bcnt, &bdq2, &bdk2, &bdv2, &blse, &bdot,
            ],
        )
        .unwrap();
        for (label, got, want) in [
            ("dq", out(&bdq2, heads * sq * d), &cpu[6]),
            ("dk", out(&bdk2, kv_heads * sk * d), &cpu[7]),
            ("dv", out(&bdv2, kv_heads * sk * d), &cpu[8]),
        ] {
            let mut worst = 0.0f64;
            for (g, w) in got.iter().zip(want) {
                worst =
                    worst.max((f64::from(*g) - f64::from(*w)).abs() / (1.0 + f64::from(*w).abs()));
            }
            eprintln!("sparse_bwd causal={causal} {label}: max err = {worst:.3e}");
            assert!(
                worst < 1e-4,
                "sparse_bwd causal={causal} {label}: err={worst}"
            );
        }
    }
}

#[test]
fn flash_pull() {
    let Ok(rt) = Runtime::shared() else { return };
    let (heads, kv_heads, sq, sk, hd) = (6usize, 2usize, 40usize, 56usize, 64usize);
    let q = rnd(heads * sq * hd, 91);
    let k_gqa = rnd(kv_heads * sk * hd, 92);
    let v_gqa = rnd(kv_heads * sk * hd, 93);
    let do_in = rnd(heads * sq * hd, 94);
    let scale = 1.0 / (hd as f32).sqrt();
    let dummy_sel = vec![0u32; sq];

    // Exact log2-domain lse and d_dot for both causal=false and causal=true
    // (including GQA `heads=6, kv_heads=2`).
    for causal in [false, true] {
        let mut lse = vec![0.0f32; heads * sq];
        let mut d_dot = vec![0.0f32; heads * sq];
        let scale_log2 = f64::from(scale) * std::f64::consts::LOG2_E;
        for h in 0..heads {
            let kvh = (h * kv_heads) / heads;
            for qi in 0..sq {
                let jlim = if causal {
                    let lim = qi as isize + sk as isize - sq as isize + 1;
                    if lim <= 0 { 0 } else { (lim as usize).min(sk) }
                } else {
                    sk
                };
                let sc: Vec<f64> = (0..jlim)
                    .map(|j| {
                        (0..hd)
                            .map(|d| {
                                f64::from(q[(h * sq + qi) * hd + d])
                                    * f64::from(k_gqa[(kvh * sk + j) * hd + d])
                            })
                            .sum::<f64>()
                            * scale_log2
                    })
                    .collect();
                let mx = sc.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let l: f64 = if mx.is_finite() {
                    sc.iter().map(|s| (s - mx).exp2()).sum()
                } else {
                    0.0
                };
                lse[h * sq + qi] = if l > 0.0 { (mx + l.log2()) as f32 } else { 0.0 };
                let mut acc = vec![0.0f64; hd];
                if l > 0.0 {
                    for j in 0..jlim {
                        let p = (sc[j] - mx).exp2() / l;
                        for d in 0..hd {
                            acc[d] += p * f64::from(v_gqa[(kvh * sk + j) * hd + d]);
                        }
                    }
                }
                let dd: f64 = (0..hd)
                    .map(|d| acc[d] * f64::from(do_in[(h * sq + qi) * hd + d]))
                    .sum();
                d_dot[h * sq + qi] = dd as f32;
            }
        }

        // First check flash_lse + flash_dot (expanded k/v for matching
        // heads=6).
        let mut k_exp = Vec::with_capacity(heads * sk * hd);
        let mut v_exp = Vec::with_capacity(heads * sk * hd);
        for h in 0..heads {
            let kvh = (h * kv_heads) / heads;
            k_exp.extend_from_slice(&k_gqa[kvh * sk * hd..(kvh + 1) * sk * hd]);
            v_exp.extend_from_slice(&v_gqa[kvh * sk * hd..(kvh + 1) * sk * hd]);
        }
        let flse = ops::flash_lse(causal, sched(32, 32, 8, 64));
        let env_lse = [
            ("heads", heads as u32),
            ("seq_q", sq as u32),
            ("seq_kv", sk as u32),
            ("head_dim", hd as u32),
        ];
        let (bq, bk_e, bv_e, bo, blse) = (
            rt.buffer_with(&q),
            rt.buffer_with(&k_exp),
            rt.buffer_with(&v_exp),
            rt.buffer::<f32>(heads * sq * hd),
            rt.buffer::<f32>(heads * sq),
        );
        run(&flse, &env_lse, &[scale], &[&bq, &bk_e, &bv_e, &bo, &blse]).unwrap();
        let got_lse = out(&blse, heads * sq);
        let fdot = ops::flash_dot();
        let (bdo, bdot) = (rt.buffer_with(&do_in), rt.buffer::<f32>(heads * sq));
        run(
            &fdot,
            &[("ht", (heads * sq) as u32), ("hd", hd as u32)],
            &[],
            &[&bo, &bdo, &bdot],
        )
        .unwrap();
        check_f32("flash_lse", &got_lse, &lse);
        check_f32("flash_dot", &out(&bdot, heads * sq), &d_dot);

        // Verify flash_pull with GQA (heads=6, kv_heads=2).
        let fpull = ops::flash_pull(causal, sched(32, 32, 32, 64));
        let env_pull = [
            ("heads", heads as u32),
            ("kv_heads", kv_heads as u32),
            ("seq_q", sq as u32),
            ("seq_kv", sk as u32),
            ("head_dim", hd as u32),
            ("block_size", 16u32),
            ("sel_k", 1u32),
        ];
        let mut cpu = vec![
            q.clone(),
            k_gqa.clone(),
            v_gqa.clone(),
            do_in.clone(),
            Vec::new(),
            vec![0.0; heads * sq * hd],
            vec![0.0; kv_heads * sk * hd],
            vec![0.0; kv_heads * sk * hd],
            lse.clone(),
            d_dot.clone(),
        ];
        let mut u32s = vec![Vec::new(); 10];
        u32s[4] = dummy_sel.clone();
        eval_kernel(&fpull, &env_pull, &[scale], &mut cpu, &u32s).unwrap();

        let (bk, bv, bsel, bdq, bdk, bdv, bl_in, bd_in) = (
            rt.buffer_with(&k_gqa),
            rt.buffer_with(&v_gqa),
            rt.buffer_with(&dummy_sel),
            rt.buffer::<f32>(heads * sq * hd),
            rt.buffer::<f32>(kv_heads * sk * hd),
            rt.buffer::<f32>(kv_heads * sk * hd),
            rt.buffer_with(&lse),
            rt.buffer_with(&d_dot),
        );
        run(
            &fpull,
            &env_pull,
            &[scale],
            &[&bq, &bk, &bv, &bdo, &bsel, &bdq, &bdk, &bdv, &bl_in, &bd_in],
        )
        .unwrap();
        check_f32(
            &format!("flash_pull_dq_c{causal}"),
            &out(&bdq, heads * sq * hd),
            &cpu[5],
        );
        check_f32(
            &format!("flash_pull_dk_c{causal}"),
            &out(&bdk, kv_heads * sk * hd),
            &cpu[6],
        );
        check_f32(
            &format!("flash_pull_dv_c{causal}"),
            &out(&bdv, kv_heads * sk * hd),
            &cpu[7],
        );
    }
}

#[test]
fn belief_parity() {
    use crate::semantics::ir::belief::{
        Order, Route, lift_gemm, lift_map, lift_reduce, mnd_cols, mnd_rows, mnd_scale, softmax_msg,
    };

    let Ok(rt) = Runtime::shared() else {
        return;
    };
    let (m, n, k) = (64usize, 128usize, 64usize);
    let mn = m * n;
    let env_mn = [("m", m as u32), ("n", n as u32)];
    let env_mk = [("m", m as u32), ("k", k as u32)];
    let env_nk = [("n", n as u32), ("k", k as u32)];
    let env_mnk = [("m", m as u32), ("n", n as u32), ("k", k as u32)];

    let mu: Vec<f32> = rnd(mn, 201).into_iter().map(|v| v * 1.5).collect();
    let gate_u: Vec<f32> = rnd(mn, 202);
    let var_in: Vec<f32> = rnd(mn, 203)
        .into_iter()
        .map(|v| 0.05 + 0.45 * (v + 1.0))
        .collect();
    let r_out: Vec<f32> = rnd(mn, 204);
    let rho_out: Vec<f32> = rnd(mn, 205)
        .into_iter()
        .map(|v| 0.1 + 0.5 * (v + 1.0))
        .collect();

    let (sm, sn) = (sym("m"), sym("n"));
    let x_e = Expr::mat(0);
    let sig_e = Expr::div(
        Expr::c(1.0),
        Expr::add(
            Expr::c(1.0),
            Expr::un(UnOp::Exp, Expr::un(UnOp::Neg, x_e.clone())),
        ),
    );
    let silu_spec = KernelSpec {
        name: "silu",
        dims: vec!["m", "n"],
        bufs: vec![
            bp("x", DType::F32, Shape::Mat(sm, sn), Access::Read),
            bp("y", DType::F32, Shape::Mat(sm, sn), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: sm,
            cols: sn,
            stores: vec![(1, Expr::mul(x_e.clone(), sig_e.clone()))],
        },
    };
    let sign_spec = KernelSpec {
        name: "sign",
        dims: vec!["m", "n"],
        bufs: silu_spec.bufs.clone(),
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: sm,
            cols: sn,
            stores: vec![(1, Expr::sel(x_e.clone(), Expr::c(1.0), Expr::c(-1.0)))],
        },
    };
    let swiglu_spec = KernelSpec {
        name: "swiglu",
        dims: vec!["m", "n"],
        bufs: vec![
            bp("g", DType::F32, Shape::Mat(sm, sn), Access::Read),
            bp("u", DType::F32, Shape::Mat(sm, sn), Access::Read),
            bp("y", DType::F32, Shape::Mat(sm, sn), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: sm,
            cols: sn,
            stores: vec![(2, Expr::mul(Expr::mul(x_e, sig_e), Expr::mat(1)))],
        },
    };

    let b_mu = rt.buffer_with(&mu);
    let b_u = rt.buffer_with(&gate_u);
    let b_vin = rt.buffer_with(&var_in);
    let b_ro = rt.buffer_with(&r_out);
    let b_rhoo = rt.buffer_with(&rho_out);

    for (spec, order, fnm, bnm) in [
        (&silu_spec, Order::Gh3, "silu_bfwd", "silu_bbwd"),
        (&sign_spec, Order::Gh5, "sign_bfwd", "sign_bbwd"),
    ] {
        let mb = lift_map(spec, 0, order, fnm, bnm).unwrap();
        let mut cf = vec![mu.clone(), vec![0.0; mn], var_in.clone(), vec![0.0; mn]];
        eval_kernel(&mb.fwd, &env_mn, &[], &mut cf, &vec![Vec::new(); 4]).unwrap();
        let (b_mout, b_vout) = (rt.buffer::<f32>(mn), rt.buffer::<f32>(mn));
        run(&mb.fwd, &env_mn, &[], &[&b_mu, &b_mout, &b_vin, &b_vout]).unwrap();
        check_f32(fnm, &out(&b_mout, mn), &cf[1]);
        check_f32(fnm, &out(&b_vout, mn), &cf[3]);

        let mut cb = vec![
            mu.clone(),
            cf[1].clone(),
            var_in.clone(),
            r_out.clone(),
            rho_out.clone(),
            vec![0.0; mn],
            vec![0.0; mn],
        ];
        eval_kernel(&mb.bwd, &env_mn, &[], &mut cb, &vec![Vec::new(); 7]).unwrap();
        let (b_rin, b_rhoin) = (rt.buffer::<f32>(mn), rt.buffer::<f32>(mn));
        run(
            &mb.bwd,
            &env_mn,
            &[],
            &[&b_mu, &b_mout, &b_vin, &b_ro, &b_rhoo, &b_rin, &b_rhoin],
        )
        .unwrap();
        check_f32(bnm, &out(&b_rin, mn), &cb[5]);
        check_f32(bnm, &out(&b_rhoin, mn), &cb[6]);
    }

    // Multi-input SwiGLU lift wrt gate buffer 0.
    let sw = lift_map(&swiglu_spec, 0, Order::Gh3, "swiglu_bfwd", "swiglu_bbwd").unwrap();
    let mut csf = vec![
        mu.clone(),
        gate_u.clone(),
        vec![0.0; mn],
        var_in.clone(),
        vec![0.0; mn],
    ];
    eval_kernel(&sw.fwd, &env_mn, &[], &mut csf, &vec![Vec::new(); 5]).unwrap();
    let (b_sm, b_sv) = (rt.buffer::<f32>(mn), rt.buffer::<f32>(mn));
    run(&sw.fwd, &env_mn, &[], &[&b_mu, &b_u, &b_sm, &b_vin, &b_sv]).unwrap();
    check_f32("swiglu_bfwd", &out(&b_sm, mn), &csf[2]);

    // Row-variance GEMM belief kernels + damping + probit-softmax readout.
    let gb = lift_gemm(Route::Adjoint, TileSchedule::default());
    let x = rnd(m * k, 206);
    let w = rnd(n * k, 207);
    let vx: Vec<f32> = rnd(m, 208)
        .into_iter()
        .map(|v| 0.05 + 0.1 * (v + 1.0))
        .collect();
    let vw: Vec<f32> = rnd(n, 209)
        .into_iter()
        .map(|v| 0.05 + 0.1 * (v + 1.0))
        .collect();
    let (bx, bw, bvx, bvw) = (
        rt.buffer_with(&x),
        rt.buffer_with(&w),
        rt.buffer_with(&vx),
        rt.buffer_with(&vw),
    );
    let (bxsq, bwsq, bvz) = (
        rt.buffer::<f32>(m),
        rt.buffer::<f32>(n),
        rt.buffer::<f32>(mn),
    );
    run(&gb.row_sq_x, &env_mk, &[], &[&bx, &bxsq]).unwrap();
    run(&gb.row_sq_w, &env_nk, &[], &[&bw, &bwsq]).unwrap();
    run(
        &gb.fwd_var,
        &env_mnk,
        &[],
        &[&bxsq, &bvx, &bwsq, &bvw, &bvz],
    )
    .unwrap();

    let mut cx = vec![x, vec![0.0; m]];
    let mut cw = vec![w, vec![0.0; n]];
    eval_kernel(&gb.row_sq_x, &env_mk, &[], &mut cx, &vec![Vec::new(); 2]).unwrap();
    eval_kernel(&gb.row_sq_w, &env_nk, &[], &mut cw, &vec![Vec::new(); 2]).unwrap();
    let mut cvz = vec![cx[1].clone(), vx, cw[1].clone(), vw, vec![0.0; mn]];
    eval_kernel(&gb.fwd_var, &env_mnk, &[], &mut cvz, &vec![Vec::new(); 5]).unwrap();
    check_f32("amp_gemm_var", &out(&bvz, mn), &cvz[4]);

    let (brt, brhot) = (rt.buffer::<f32>(mn), rt.buffer::<f32>(mn));
    run(
        &gb.damp,
        &env_mn,
        &[],
        &[&b_ro, &b_rhoo, &bvz, &brt, &brhot],
    )
    .unwrap();
    let mut cd = vec![r_out, rho_out, cvz[4].clone(), vec![0.0; mn], vec![0.0; mn]];
    eval_kernel(&gb.damp, &env_mn, &[], &mut cd, &vec![Vec::new(); 5]).unwrap();
    check_f32("amp_damp_r", &out(&brt, mn), &cd[3]);
    check_f32("amp_damp_rho", &out(&brhot, mn), &cd[4]);

    let sm_spec = softmax_msg();
    let probs: Vec<f32> = rnd(mn, 210)
        .into_iter()
        .map(|v| 0.01 + 0.45 * (v + 1.0))
        .collect();
    let targets: Vec<f32> = (0..mn)
        .map(|i| if i % n == 0 { 1.0 } else { 0.0 })
        .collect();
    let (bp_buf, bt_buf, bsr, bsrho) = (
        rt.buffer_with(&probs),
        rt.buffer_with(&targets),
        rt.buffer::<f32>(mn),
        rt.buffer::<f32>(mn),
    );
    run(
        &sm_spec,
        &env_mn,
        &[],
        &[&bp_buf, &bt_buf, &bvz, &bsr, &bsrho],
    )
    .unwrap();
    let mut cs = vec![probs, targets, cvz[4].clone(), vec![0.0; mn], vec![0.0; mn]];
    eval_kernel(&sm_spec, &env_mn, &[], &mut cs, &vec![Vec::new(); 5]).unwrap();
    check_f32("amp_sm_r", &out(&bsr, mn), &cs[3]);
    check_f32("amp_sm_rho", &out(&bsrho, mn), &cs[4]);

    // RowReduce::Sum + RowReduce::Max belief lift parity on Metal 4.
    let sq_spec = KernelSpec {
        name: "sq_red",
        dims: vec!["m", "n"],
        bufs: vec![
            bp("x", DType::F32, Shape::Mat(sm, sn), Access::Read),
            bp("y", DType::F32, Shape::Vec(sm), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: sm,
            cols: sn,
            op: crate::semantics::ir::ReduceOp::Sum,
            map_in: Expr::mul(Expr::mat(0), Expr::mat(0)),
            out_buf: 1,
            post: vec![],
        },
    };
    let rb = lift_reduce(
        &sq_spec,
        0,
        Order::Gh3,
        ["ir_sq_fm", "ir_sq_fv", "ir_sq_rn", "ir_sq_bw"],
    )
    .unwrap();
    let (b_rm, b_rv) = (rt.buffer::<f32>(m), rt.buffer::<f32>(m));
    run(&rb.fwd_mean, &env_mn, &[], &[&b_mu, &b_rm, &b_vin]).unwrap();
    run(&rb.fwd_var, &env_mn, &[], &[&b_mu, &b_rv, &b_vin]).unwrap();
    let mut crm = vec![mu.clone(), vec![0.0; m], var_in.clone()];
    let mut crv = vec![mu.clone(), vec![0.0; m], var_in.clone()];
    eval_kernel(&rb.fwd_mean, &env_mn, &[], &mut crm, &vec![Vec::new(); 3]).unwrap();
    eval_kernel(&rb.fwd_var, &env_mn, &[], &mut crv, &vec![Vec::new(); 3]).unwrap();
    check_f32("ir_sq_fm", &out(&b_rm, m), &crm[1]);
    check_f32("ir_sq_fv", &out(&b_rv, m), &crv[1]);

    // Corrected Grothendieck-MND kernels parity on Metal 4.
    let mr = mnd_rows("ir_mnd_r");
    let mc = mnd_cols("ir_mnd_c");
    let ms = mnd_scale("ir_mnd_s");
    let env_nm = [("n", n as u32), ("m", m as u32)];
    let (b_g, b_m0) = (rt.buffer_with(&mu), rt.buffer_with(&gate_u));
    let (b_rb, b_rva) = (rt.buffer::<f32>(m), rt.buffer_with(&vec![0.1f32; m]));
    let (b_cb, b_cva) = (rt.buffer::<f32>(n), rt.buffer_with(&vec![0.1f32; n]));
    run(&mr, &env_mn, &[0.8], &[&b_g, &b_m0, &b_rb, &b_rva]).unwrap();
    run(&mc, &env_nm, &[0.8], &[&b_g, &b_m0, &b_cb, &b_cva]).unwrap();
    let mut cr = vec![mu.clone(), gate_u.clone(), vec![0.0; m], vec![0.1; m]];
    let mut cc = vec![mu.clone(), gate_u.clone(), vec![0.0; n], vec![0.1; n]];
    eval_kernel(&mr, &env_mn, &[0.8], &mut cr, &vec![Vec::new(); 4]).unwrap();
    eval_kernel(&mc, &env_nm, &[0.8], &mut cc, &vec![Vec::new(); 4]).unwrap();
    check_f32("ir_mnd_r", &out(&b_rva, m), &cr[3]);
    check_f32("ir_mnd_c", &out(&b_cva, n), &cc[3]);
    let r_mean = cr[3].iter().sum::<f32>() / m as f32;
    let c_mean = cc[3].iter().sum::<f32>() / n as f32;
    let b_mat = rt.buffer_with(&mu);
    run(
        &ms,
        &env_mn,
        &[r_mean, c_mean, 1.0e-5],
        &[&b_mat, &b_rva, &b_cva],
    )
    .unwrap();
    let mut cms = vec![mu, cr[3].clone(), cc[3].clone()];
    eval_kernel(
        &ms,
        &env_mn,
        &[r_mean, c_mean, 1.0e-5],
        &mut cms,
        &vec![Vec::new(); 3],
    )
    .unwrap();
    check_f32("ir_mnd_s", &out(&b_mat, mn), &cms[0]);
}

#[test]
fn bo_topk() {
    let Ok(rt) = Runtime::shared() else { return };
    let env = [("rows", 2), ("cols", 8), ("k", 3)];
    let inp = vec![
        3.0f32, 1.0, 1.0, 4.0, 2.0, 5.0, 0.5, 9.0, 2.0, 2.0, 0.25, 7.0, 2.0, 1.0, 8.0, 0.25,
    ];
    for largest in [false, true] {
        let spec = crate::semantics::ir::bo::bo_topk(largest);
        let b_in = rt.buffer_with(&inp);
        let b_val = rt.buffer::<f32>(6);
        let b_idx = rt.buffer::<f32>(6);
        run(&spec, &env, &[], &[&b_in, &b_val, &b_idx]).unwrap();
        let mut c = vec![inp.clone(), vec![0.0f32; 6], vec![0.0f32; 6]];
        eval_kernel(&spec, &env, &[], &mut c, &vec![Vec::new(); 3]).unwrap();
        check_f32("bo_topk_val", &out(&b_val, 6), &c[1]);
        check_f32("bo_topk_idx", &out(&b_idx, 6), &c[2]);
    }
}
