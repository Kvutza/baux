//! Live Apple M4 Metal 4 compile-audit & GPU parity tests for
//! `baux::ir::metal`.
//!
//! Every pattern is emitted by `emit_metal`, compiled through
//! `compile_audited` (spills and FP atomics must be 0), dispatched on the live
//! GPU and compared against an independent `f64` CPU reference.

use metal::{Buffer, MTLSize};

use crate::engine::AuditStats;
use crate::metal::compile_audited;
use ::cpu::cpu::eval_kernel;
use ::msl::metal::{arg_words, emit_metal, emit_program, launch};
use ::ops::ops;
use ::uop::uop::Access;
use ::uop::uop::AttnMask;
use ::uop::uop::BufParam;
use ::uop::uop::DType;
use ::uop::uop::Dim;
use ::uop::uop::Expr;
use ::uop::uop::KernelSpec;
use ::uop::uop::Pattern;
use ::uop::uop::Program;
use ::uop::uop::ReduceOp;
use ::uop::uop::ScalarParam;
use ::uop::uop::Shape;
use ::uop::uop::TileSchedule;
use ::uop::uop::UnOp;
use baux::apple_gpu::*;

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
        // (name, mask, canvas0, heads, seq_q, seq_kv, head_dim, lit_dim, threads)
        (
            "flash_causal",
            AttnMask::Causal,
            0u32,
            2usize,
            70usize,
            70usize,
            150usize,
            false,
            32u32,
        ),
        ("flash_full", AttnMask::None, 0, 3, 11, 45, 64, true, 128),
        // Canvas start (40) straddles a 32-row tile boundary (rows 32..64).
        (
            "flash_canvas",
            AttnMask::Canvas,
            40,
            2,
            70,
            70,
            64,
            true,
            128,
        ),
    ];
    for (name, mask, c0, heads, sq, skv, hd, lit_dim, threads) in cases {
        let dim = if lit_dim {
            Dim::Lit(hd as u32)
        } else {
            sym("hd")
        };
        let qs = Shape::Mat(sym("sq"), dim);
        let ks = Shape::Mat(sym("skv"), dim);
        let spec = KernelSpec {
            name,
            dims: if mask == AttnMask::Canvas {
                vec!["sq", "skv", "heads", "canvas0"]
            } else if lit_dim {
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
                mask,
                canvas0: if mask == AttnMask::Canvas {
                    sym("canvas0")
                } else {
                    Dim::Lit(0)
                },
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
            ("canvas0", c0),
        ];
        run(&spec, &env, &[], &[&bq, &bk, &bv, &bo]).unwrap();
        let mut want = vec![0.0f64; heads * sq * hd];
        let scale = 1.0 / (hd as f64).sqrt();
        let visible = |i: usize, j: usize| -> bool {
            let qa = i + (skv - sq);
            match mask {
                AttnMask::None => true,
                AttnMask::Causal => j <= qa,
                AttnMask::Canvas => {
                    if qa < c0 as usize {
                        j <= qa
                    } else {
                        j < c0 as usize || j == qa
                    }
                }
            }
        };
        for h in 0..heads {
            for i in 0..sq {
                let ok: Vec<usize> = (0..skv).filter(|&j| visible(i, j)).collect();
                let sc: Vec<f64> = ok
                    .iter()
                    .map(|&j| {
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
                    let acc: f64 = ok
                        .iter()
                        .enumerate()
                        .map(|(idx, &j)| ws[idx] * f64::from(v[(h * skv + j) * hd + d]))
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
    use crate::ir_metal::encode_f16;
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
    use crate::ir_metal::{decode_f16, encode_f16};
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
    use crate::{BenchConfig, ContextTuner, IrMetalTarget, Tunable, TuneCache};
    use baux::config::turbo_enn;
    use baux::hash::AffineKey;
    use baux::optimizer_config::CandidateSampler;
    use baux::semantics::autotune::ShapeContext;
    use baux::strategy::Strategy;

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

    // Exact log2-domain lse and d_dot for none/causal/canvas masks
    // (including GQA `heads=6, kv_heads=2`; canvas0=44 of sk=56).
    for (mask, c0) in [
        (AttnMask::None, 0u32),
        (AttnMask::Causal, 0),
        (AttnMask::Canvas, 44),
    ] {
        let causal = mask == AttnMask::Causal;
        let mut lse = vec![0.0f32; heads * sq];
        let mut d_dot = vec![0.0f32; heads * sq];
        let scale_log2 = f64::from(scale) * std::f64::consts::LOG2_E;
        for h in 0..heads {
            let kvh = (h * kv_heads) / heads;
            for qi in 0..sq {
                let qa = qi as isize + sk as isize - sq as isize;
                let ok: Vec<usize> = (0..sk)
                    .filter(|&j| match mask {
                        AttnMask::None => true,
                        AttnMask::Causal => (j as isize) <= qa,
                        AttnMask::Canvas => {
                            if qa < c0 as isize {
                                (j as isize) <= qa
                            } else {
                                (j as u32) < c0 || (j as isize) == qa
                            }
                        }
                    })
                    .collect();
                let sc: Vec<f64> = ok
                    .iter()
                    .map(|&j| {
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
                    for (idx, &j) in ok.iter().enumerate() {
                        let p = (sc[idx] - mx).exp2() / l;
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
        let flse = if mask == AttnMask::Canvas {
            let mut s = ops::flash_canvas(sched(32, 32, 8, 128));
            s.name = "flash_lse_canvas";
            s.bufs.push(bp(
                "lse",
                DType::F32,
                Shape::Mat(Dim::Var(0), Dim::Var(1)),
                Access::Write,
            ));
            s
        } else {
            ops::flash_lse(causal, sched(32, 32, 8, 128))
        };
        let env_lse = [
            ("heads", heads as u32),
            ("seq_q", sq as u32),
            ("seq_kv", sk as u32),
            ("head_dim", hd as u32),
            ("canvas0", c0),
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
        let fpull = if mask == AttnMask::Canvas {
            ops::canvas_pull(sched(32, 32, 32, 128))
        } else {
            ops::flash_pull(causal, sched(32, 32, 32, 128))
        };
        let env_pull = [
            ("heads", heads as u32),
            ("kv_heads", kv_heads as u32),
            ("seq_q", sq as u32),
            ("seq_kv", sk as u32),
            ("head_dim", hd as u32),
            ("block_size", 16u32),
            ("sel_k", 1u32),
            ("canvas0", c0),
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
    use ::belief::belief::{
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
            op: ::uop::uop::ReduceOp::Sum,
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
        let spec = ::bo::bo::bo_topk(largest);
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

#[test]
fn test_tunetopk() {
    use crate::{BenchConfig, ContextTuner, IrMetalTarget, Tunable, TuneCache};
    use baux::hash::AffineKey;
    use baux::semantics::autotune::ShapeContext;

    let Ok(_) = Runtime::shared() else { return };
    let (rows, cols, k) = (64usize, 2048usize, 8usize);
    let env = vec![
        ("rows", rows as u32),
        ("cols", cols as u32),
        ("k", k as u32),
    ];
    let spec = ::bo::bo::bo_topk(true);
    let inp = rnd(rows * cols, 991);
    let vals = vec![0.0f32; rows * k];
    let idxs = vec![0.0f32; rows * k];
    let ctx = ShapeContext::new(rows as u64, cols as u64, 1, k as u64);
    let bench = BenchConfig {
        warmup: 2,
        pairs: 3,
        iters: 4,
        ..BenchConfig::default()
    };
    let target =
        IrMetalTarget::new(spec, env, vec![], vec![inp, vals, idxs], vec![vec![]; 3], 4).unwrap();
    let tuner =
        ContextTuner::new(target, TuneCache::memory(), bench).with_key(AffineKey::new(0x2026_1220));
    let (tuner, rep) = tuner.tune(ctx, 10).unwrap();
    assert_eq!(rep.stats.spill_bytes, 0);
    assert_eq!(rep.stats.fp_atomics, 0);
    assert_eq!(
        rep.trials, 4,
        "CSP must exhaust 4 legal thread counts and stop"
    );
    eprintln!(
        "IR_TOPK_M4 winner={} threads={} p50={:.1}us p99={:.1}us regs={} smem={}B trials={} promos={}",
        tuner.target().tag(rep.winner),
        rep.winner.threads,
        rep.sample.p50_ns / 1e3,
        rep.sample.p99_ns / 1e3,
        rep.stats.regs,
        rep.stats.smem,
        rep.trials,
        rep.promotions,
    );
}

#[test]
fn test_tilegraph() {
    use ::msl::tile::emit_metal as emit_tg_metal;
    use ::tiles::tile::{
        OptConfig, TileTarget, eval_cpu, flash_graph, gemm_graph, opt_graph, polar_graph,
    };
    let Ok(rt) = Runtime::shared() else { return };
    let target = TileTarget::metal_apple();

    // 1. Unified TileGraph GEMM (32x32x32) live on Apple M4 Metal 4 vs CPU.
    let mut g_gemm = gemm_graph(target, 32, 32, 32, DType::F32, false, false);
    opt_graph(&mut g_gemm, target, OptConfig::default()).unwrap();
    let mt_g = emit_tg_metal(&g_gemm, target, &[("k", 32)]).unwrap();
    let (pipe_g, st_g) = compile_audited(
        &rt,
        &mt_g.msl,
        &[],
        &mt_g.name,
        &mt_g.name,
        PipeSpec::default(),
    )
    .unwrap_or_else(|e| panic!("tile_gemm: {e:?}\n{}", mt_g.msl));
    assert_eq!(st_g.spill_bytes, 0, "tile_gemm spills");
    assert_eq!(st_g.fp_atomics, 0, "tile_gemm fp atomics");
    let a = rnd(1024, 301);
    let b = rnd(1024, 302);
    let ba = rt.buffer_with(&a);
    let bb = rt.buffer_with(&b);
    let bc = rt.buffer::<f32>(1024);
    let p_dummy = [0.0f32; 4];
    let cmd = rt.queue.new_command_buffer();
    let enc = cmd.new_compute_command_encoder();
    enc.set_compute_pipeline_state(&pipe_g);
    enc.set_buffer(0, Some(&ba), 0);
    enc.set_buffer(1, Some(&bb), 0);
    enc.set_buffer(2, Some(&bc), 0);
    enc.set_bytes(3, 16, p_dummy.as_ptr().cast());
    enc.dispatch_thread_groups(
        MTLSize::new(
            mt_g.groups[0] as u64,
            mt_g.groups[1] as u64,
            mt_g.groups[2] as u64,
        ),
        MTLSize::new(mt_g.threads as u64, 1, 1),
    );
    enc.end_encoding();
    cmd.commit();
    cmd.wait_until_completed();
    let cpu_g = eval_cpu(&g_gemm, &[a, b], &[], &[("k", 32)]).unwrap();
    check_f32("tilegraph_gemm", &out(&bc, 1024), &cpu_g[2]);

    // 1b. Multi-tile hardware matmul2d TileGraph (128x128x128, bm=bn=64, bk=32,
    // sg=8)     across F32, F16->F32, and Bf16->F32 (NN + NT) live on Apple M4.
    let m4_8 = TileTarget::Metal4 {
        simdgroups: 8,
        sram_bytes: 32 * 1024,
    };
    let (tm, tn, tk) = (128usize, 128usize, 128usize);
    let a_big = rnd(tm * tk, 311);
    let b_big = rnd(tk * tn, 312);
    for (dt, tb, tol) in [
        (DType::F32, false, 1.0e-3f64),
        (DType::F16, false, 3.0e-2f64),
        (DType::Bf16, true, 6.0e-2f64),
    ] {
        let gg = gemm_graph(m4_8, 64, 64, 32, dt, false, tb);
        let mt = emit_tg_metal(&gg, m4_8, &[("m", 128), ("n", 128), ("k", 128)]).unwrap();
        assert_eq!(mt.groups, [2, 2, 1]);
        assert_eq!(mt.smem_bytes, 0);
        let (pp, st) = compile_audited(&rt, &mt.msl, &[], &mt.name, &mt.name, PipeSpec::default())
            .unwrap_or_else(|e| panic!("tile_gemm_big {dt:?}: {e:?}\n{}", mt.msl));
        assert_eq!(st.spill_bytes, 0, "tile_gemm_big spills");
        assert_eq!(st.fp_atomics, 0, "tile_gemm_big atomics");
        let (ba_b, bb_b) = match dt {
            DType::F16 => (
                rt.buffer_with(
                    &a_big
                        .iter()
                        .map(|&v| crate::ir_metal::encode_f16(v))
                        .collect::<Vec<_>>(),
                ),
                rt.buffer_with(
                    &b_big
                        .iter()
                        .map(|&v| crate::ir_metal::encode_f16(v))
                        .collect::<Vec<_>>(),
                ),
            ),
            DType::Bf16 => (
                rt.buffer_with(
                    &a_big
                        .iter()
                        .map(|&v| crate::ir_metal::encode_bf16(v))
                        .collect::<Vec<_>>(),
                ),
                rt.buffer_with(
                    &b_big
                        .iter()
                        .map(|&v| crate::ir_metal::encode_bf16(v))
                        .collect::<Vec<_>>(),
                ),
            ),
            _ => (rt.buffer_with(&a_big), rt.buffer_with(&b_big)),
        };
        let bc_b = rt.buffer::<f32>(tm * tn);
        let cb = rt.queue.new_command_buffer();
        let en = cb.new_compute_command_encoder();
        en.set_compute_pipeline_state(&pp);
        en.set_buffer(0, Some(&ba_b), 0);
        en.set_buffer(1, Some(&bb_b), 0);
        en.set_buffer(2, Some(&bc_b), 0);
        en.set_bytes(3, 16, p_dummy.as_ptr().cast());
        en.dispatch_thread_groups(
            MTLSize::new(mt.groups[0] as u64, mt.groups[1] as u64, 1),
            MTLSize::new(mt.threads as u64, 1, 1),
        );
        en.end_encoding();
        cb.commit();
        cb.wait_until_completed();
        let got = out(&bc_b, tm * tn);
        let mut worst = 0.0f64;
        for i in 0..tm {
            for j in 0..tn {
                let mut acc = 0.0f64;
                for p in 0..tk {
                    let av = f64::from(a_big[i * tk + p]);
                    let bv = f64::from(if tb {
                        b_big[j * tk + p]
                    } else {
                        b_big[p * tn + j]
                    });
                    acc += av * bv;
                }
                let err = (f64::from(got[i * tn + j]) - acc).abs() / (1.0 + acc.abs());
                worst = worst.max(err);
            }
        }
        eprintln!(
            "tilegraph_gemm128 {dt:?} tb={tb}: regs={} smem={}B spills={}B max_err={worst:.3e}",
            st.regs, st.smem, st.spill_bytes
        );
        assert!(worst < tol, "tilegraph_gemm128 {dt:?} err={worst}");
    }

    // 2. Unified TileGraph Polar Express (32x32, 2 iters) live on Apple M4 vs CPU.
    let mut g_pol = polar_graph(target, 32, 2, DType::F32);
    opt_graph(&mut g_pol, target, OptConfig::default()).unwrap();
    let mt_p = emit_tg_metal(&g_pol, target, &[]).unwrap();
    let (pipe_p, st_p) = compile_audited(
        &rt,
        &mt_p.msl,
        &[],
        &mt_p.name,
        &mt_p.name,
        PipeSpec::default(),
    )
    .unwrap_or_else(|e| panic!("tile_polar: {e:?}\n{}", mt_p.msl));
    assert_eq!(st_p.spill_bytes, 0, "tile_polar spills");
    assert_eq!(st_p.fp_atomics, 0, "tile_polar fp atomics");
    let x: Vec<f32> = rnd(1024, 303).into_iter().map(|v| v * 0.1).collect();
    let bx = rt.buffer_with(&x);
    let coeffs = [2.0f32, -1.5, 0.5];
    let cmd2 = rt.queue.new_command_buffer();
    let enc2 = cmd2.new_compute_command_encoder();
    enc2.set_compute_pipeline_state(&pipe_p);
    enc2.set_buffer(0, Some(&bx), 0);
    enc2.set_bytes(1, 12, coeffs.as_ptr().cast());
    enc2.dispatch_thread_groups(
        MTLSize::new(1, 1, 1),
        MTLSize::new(mt_p.threads as u64, 1, 1),
    );
    enc2.end_encoding();
    cmd2.commit();
    cmd2.wait_until_completed();
    let cpu_p = eval_cpu(&g_pol, &[x], &coeffs, &[]).unwrap();
    check_f32("tilegraph_polar", &out(&bx, 1024), &cpu_p[0]);

    // 3. Unified TileGraph FlashAttention (32x32, d=32, one KV tile) live on
    // Apple M4 vs CPU.
    let g_fl = flash_graph(target, DType::F32, 32);
    let env = [("seq_kv", 32u32)];
    let mt_f = emit_tg_metal(&g_fl, target, &env).unwrap();
    let (pipe_f, st_f) = compile_audited(
        &rt,
        &mt_f.msl,
        &[],
        &mt_f.name,
        &mt_f.name,
        PipeSpec::default(),
    )
    .unwrap_or_else(|e| panic!("tile_flash: {e:?}\n{}", mt_f.msl));
    assert_eq!(st_f.spill_bytes, 0, "tile_flash spills");
    assert_eq!(st_f.fp_atomics, 0, "tile_flash fp atomics");
    let q = rnd(1024, 304);
    let k = rnd(1024, 305);
    let v = rnd(1024, 306);
    let scale = [0.25f32; 4];
    let (bq, bk, bv) = (rt.buffer_with(&q), rt.buffer_with(&k), rt.buffer_with(&v));
    let bo = rt.buffer::<f32>(1024);
    let cmd3 = rt.queue.new_command_buffer();
    let enc3 = cmd3.new_compute_command_encoder();
    enc3.set_compute_pipeline_state(&pipe_f);
    enc3.set_buffer(0, Some(&bq), 0);
    enc3.set_buffer(1, Some(&bk), 0);
    enc3.set_buffer(2, Some(&bv), 0);
    enc3.set_buffer(3, Some(&bo), 0);
    enc3.set_bytes(4, 16, scale.as_ptr().cast());
    enc3.dispatch_thread_groups(
        MTLSize::new(1, 1, 1),
        MTLSize::new(mt_f.threads as u64, 1, 1),
    );
    enc3.end_encoding();
    cmd3.commit();
    cmd3.wait_until_completed();
    let cpu_f = eval_cpu(&g_fl, &[q, k, v], &scale, &env).unwrap();
    check_f32("tilegraph_flash", &out(&bo, 1024), &cpu_f[3]);
}

#[test]
fn test_sparsetops() {
    let Ok(rt) = Runtime::shared() else { return };
    let (h, kvh, sq, sk, d, bs, selk) =
        (8usize, 1usize, 128usize, 128usize, 64usize, 64usize, 2usize);
    let qb = sq.div_ceil(bs);
    let q = rnd(h * sq * d, 401);
    let k = rnd(kvh * sk * d, 402);
    let v = rnd(kvh * sk * d, 403);
    let do_v = rnd(h * sq * d, 404);
    let sel = vec![0u32, 0u32, 0u32, 1u32];
    let cnt = vec![1u32, 2u32];
    let scale = 1.0 / (d as f32).sqrt();
    let env = [
        ("heads", h as u32),
        ("kv_heads", kvh as u32),
        ("seq_q", sq as u32),
        ("seq_kv", sk as u32),
        ("head_dim", d as u32),
        ("block_size", bs as u32),
        ("sel_k", selk as u32),
        ("q_blocks", qb as u32),
    ];
    let sc = TileSchedule::metal4_tops(32, 32, 4, false);
    let slse = ops::sparse_lse(true, sc);
    let sbwd = ops::sparse_hbwd(true, sc);
    let mut cpu_f = vec![
        q.clone(),
        k.clone(),
        v.clone(),
        vec![],
        vec![],
        vec![0.0; h * sq * d],
        vec![0.0; h * sq],
    ];
    let uf = vec![
        vec![],
        vec![],
        vec![],
        sel.clone(),
        cnt.clone(),
        vec![],
        vec![],
    ];
    eval_kernel(&slse, &env, &[scale], &mut cpu_f, &uf).unwrap();
    let mut cpu_dot = vec![cpu_f[5].clone(), do_v.clone(), vec![0.0; h * sq]];
    eval_kernel(
        &ops::flash_dot(),
        &[("ht", (h * sq) as u32), ("hd", d as u32)],
        &[],
        &mut cpu_dot,
        &vec![Vec::new(); 3],
    )
    .unwrap();
    let mut cpu_b = vec![
        q.clone(),
        k.clone(),
        v.clone(),
        do_v.clone(),
        vec![],
        vec![],
        vec![0.0; h * sq * d],
        vec![0.0; h * sk * d],
        vec![0.0; h * sk * d],
        cpu_f[6].clone(),
        cpu_dot[2].clone(),
    ];
    let ub = vec![
        vec![],
        vec![],
        vec![],
        vec![],
        sel.clone(),
        cnt.clone(),
        vec![],
        vec![],
        vec![],
        vec![],
        vec![],
    ];
    eval_kernel(&sbwd, &env, &[scale], &mut cpu_b, &ub).unwrap();
    let (bq, bk, bv, bdo) = (
        rt.buffer_with(&q),
        rt.buffer_with(&k),
        rt.buffer_with(&v),
        rt.buffer_with(&do_v),
    );
    let (bsel, bcnt) = (rt.buffer_with(&sel), rt.buffer_with(&cnt));
    let (bo, blse, bdot) = (
        rt.buffer::<f32>(h * sq * d),
        rt.buffer::<f32>(h * sq),
        rt.buffer::<f32>(h * sq),
    );
    let (bdq, bdk, bdv) = (
        rt.buffer::<f32>(h * sq * d),
        rt.buffer::<f32>(h * sk * d),
        rt.buffer::<f32>(h * sk * d),
    );
    run(
        &slse,
        &env,
        &[scale],
        &[&bq, &bk, &bv, &bsel, &bcnt, &bo, &blse],
    )
    .unwrap();
    check_f32("sparse_lse_tops_out", &out(&bo, h * sq * d), &cpu_f[5]);
    check_f32("sparse_lse_tops_lse", &out(&blse, h * sq), &cpu_f[6]);
    run(
        &ops::flash_dot(),
        &[("ht", (h * sq) as u32), ("hd", d as u32)],
        &[],
        &[&bo, &bdo, &bdot],
    )
    .unwrap();
    run(
        &sbwd,
        &env,
        &[scale],
        &[
            &bq, &bk, &bv, &bdo, &bsel, &bcnt, &bdq, &bdk, &bdv, &blse, &bdot,
        ],
    )
    .unwrap();
    check_f32("sparse_hbwd_tops_dq", &out(&bdq, h * sq * d), &cpu_b[6]);
    check_f32("sparse_hbwd_tops_dk", &out(&bdk, h * sk * d), &cpu_b[7]);
    check_f32("sparse_hbwd_tops_dv", &out(&bdv, h * sk * d), &cpu_b[8]);

    // Split-Q reverse-indexed tops (`sparse_sbwd` + `gqa_sum`) must reproduce
    // the CPU-verified hbwd outputs. rev: kv0 <- qb0,qb1 ; kv1 <- qb1.
    let sc8 = TileSchedule::metal4_tops(32, 32, 8, false);
    let sbwd = ops::sparse_sbwd(true, sc8);
    let mut env2 = env.to_vec();
    env2.push(("dk_heads", 16));
    env2.push(("q_blkp1", 3));
    env2.push(("rev_len", 4));
    let revoff: Vec<u32> = vec![0, 2, 3];
    let revq: Vec<u32> = vec![0, 1, 1];
    let (brevoff, brevq) = (rt.buffer_with(&revoff), rt.buffer_with(&revq));
    let (bdkh, bdvh) = (rt.buffer::<f32>(16 * sk * d), rt.buffer::<f32>(16 * sk * d));
    let sbwd_src = emit_metal(&sbwd).expect("sbwd emit");
    assert!(
        sbwd_src.contains("REV_MODE 1"),
        "sbwd tops rev path not emitted"
    );
    run(
        &sbwd,
        &env2,
        &[scale],
        &[
            &bq, &bk, &bv, &bdo, &bsel, &bcnt, &bdq, &bdkh, &bdvh, &blse, &bdot, &brevoff, &brevq,
        ],
    )
    .unwrap();
    check_f32("sparse_sbwd_tops_dq", &out(&bdq, h * sq * d), &cpu_b[6]);
    let (bdkout, bvout) = (rt.buffer::<f32>(h * sk * d), rt.buffer::<f32>(h * sk * d));
    run(
        &ops::gqa_sum(),
        &[("outer", 1), ("reduce", 16), ("inner", (sk * d) as u32)],
        &[],
        &[&bdkh, &bdvh, &bdkout, &bvout],
    )
    .unwrap();
    // gqa_sum collapses heads into kv_heads=1: reference is the head-sum.
    let sumheads = |src: &[f32]| -> Vec<f32> {
        let mut acc = vec![0.0f32; sk * d];
        for head in 0..h {
            for (a, b) in acc.iter_mut().zip(&src[head * sk * d..(head + 1) * sk * d]) {
                *a += *b;
            }
        }
        acc
    };
    check_f32(
        "sparse_sbwd_tops_dk",
        &out(&bdkout, sk * d),
        &sumheads(&cpu_b[7]),
    );
    check_f32(
        "sparse_sbwd_tops_dv",
        &out(&bvout, sk * d),
        &sumheads(&cpu_b[8]),
    );

    // Verify BF16 sparse_lse + sparse_hbwd compile cleanly with 0 B spills on M4.
    let mut slse_bf = slse;
    slse_bf.name = "sparse_lse_bf16";
    for i in [0usize, 1, 2, 5] {
        slse_bf.bufs[i].dtype = DType::Bf16;
    }
    let mut sbwd_bf = sbwd;
    sbwd_bf.name = "sparse_hbwd_bf16";
    for i in [0usize, 1, 2, 3, 6, 7, 8] {
        sbwd_bf.bufs[i].dtype = DType::Bf16;
    }
    for sp in [&slse_bf, &sbwd_bf] {
        let src = emit_metal(sp).unwrap();
        let (_, st) = compile_audited(&rt, &src, &[], sp.name, sp.name, PipeSpec::default())
            .unwrap_or_else(|e| panic!("{} audit: {e:?}", sp.name));
        eprintln!(
            "ir_metal {}: regs={} smem={}B spills={}B atomics={}",
            sp.name, st.regs, st.smem, st.spill_bytes, st.fp_atomics
        );
        assert_eq!(st.spill_bytes, 0);
        assert_eq!(st.fp_atomics, 0);
    }

    // Verify flat `moe_sum` and coalesced row-major `row_accum` vs CPU.
    let ms = bayesop::lower::mhc::moe_sum();
    let x_m = rnd(64 * 3 * 64, 405);
    let mut cm = vec![x_m.clone(), vec![0.0; 64 * 64]];
    let me = [("outer", 64), ("reduce", 3), ("inner", 64)];
    eval_kernel(&ms, &me, &[], &mut cm, &vec![Vec::new(); 2]).unwrap();
    let (bxm, bom) = (rt.buffer_with(&x_m), rt.buffer::<f32>(64 * 64));
    run(&ms, &me, &[], &[&bxm, &bom]).unwrap();
    check_f32("moe_sum_flat", &out(&bom, 64 * 64), &cm[1]);

    let ra = ops::row_accum();
    let (w, v_n, t_n) = (32usize, 64usize, 16usize);
    let dst0 = rnd(v_n * w, 406);
    let src_r = rnd(t_n * w, 407);
    let uniq: Vec<u32> = (0..8).map(|i| (i * 7) % (v_n as u32)).collect();
    let off: Vec<u32> = (0..8).map(|i| i * 2).collect();
    let cnt_r = vec![2u32; 8];
    let rows: Vec<u32> = (0..t_n as u32).collect();
    let re = [
        ("width", w as u32),
        ("vocab", v_n as u32),
        ("slots", 8),
        ("tokens", t_n as u32),
        ("pairs", t_n as u32),
    ];
    let mut cr = vec![dst0.clone(), vec![], src_r.clone(), vec![], vec![], vec![]];
    let ur = vec![
        vec![],
        uniq.clone(),
        vec![],
        off.clone(),
        cnt_r.clone(),
        rows.clone(),
    ];
    eval_kernel(&ra, &re, &[0.5], &mut cr, &ur).unwrap();
    let (bdst, buniq, bsrc, boff, bcnt_r, brows) = (
        rt.buffer_with(&dst0),
        rt.buffer_with(&uniq),
        rt.buffer_with(&src_r),
        rt.buffer_with(&off),
        rt.buffer_with(&cnt_r),
        rt.buffer_with(&rows),
    );
    run(
        &ra,
        &re,
        &[0.5],
        &[&bdst, &buniq, &bsrc, &boff, &bcnt_r, &brows],
    )
    .unwrap();
    check_f32("row_accum", &out(&bdst, v_n * w), &cr[0]);
}

/// Production-shape (`mhc4`: h=8, kvh=1, T=4096, d=64) `sparse_hbwd`
/// simdgroup-count sweep. Diagnostic only; prints medians and cross-sg
/// output agreement, asserts nothing about speed.
#[test]
#[ignore = "Manual live-GPU hbwd sg sweep; run with -- --ignored --nocapture"]
fn test_hbwdsweep() {
    let Ok(rt) = Runtime::shared() else { return };
    let (h, kvh, sq, sk, d, bs, selk) =
        (8usize, 1usize, 4096usize, 4096usize, 64usize, 64u32, 3u32);
    let qb = (sq as u32).div_ceil(bs) as usize;
    let env = [
        ("heads", h as u32),
        ("kv_heads", kvh as u32),
        ("seq_q", sq as u32),
        ("seq_kv", sk as u32),
        ("head_dim", d as u32),
        ("block_size", bs),
        ("sel_k", selk),
        ("q_blocks", qb as u32),
    ];
    let mut sel = vec![0u32; qb * selk as usize];
    for b in 0..qb {
        sel[b * 3] = 0;
        sel[b * 3 + 1] = ((b / 2) % qb) as u32;
        sel[b * 3 + 2] = b as u32;
    }
    let cnt = vec![3u32; qb];
    let scale = 1.0f32 / (d as f32).sqrt();
    let q = rnd(h * sq * d, 601);
    let k = rnd(kvh * sk * d, 602);
    let v = rnd(kvh * sk * d, 603);
    let dov = rnd(h * sq * d, 604);
    let lse: Vec<f32> = rnd(h * sq, 605).iter().map(|x| x * 2.0 - 6.0).collect();
    let dot: Vec<f32> = rnd(h * sq, 606).iter().map(|x| x * 0.1).collect();
    let (bq, bk, bv, bdo) = (
        rt.buffer_with(&q),
        rt.buffer_with(&k),
        rt.buffer_with(&v),
        rt.buffer_with(&dov),
    );
    let (bsel, bcnt) = (rt.buffer_with(&sel), rt.buffer_with(&cnt));
    let (blse, bdot) = (rt.buffer_with(&lse), rt.buffer_with(&dot));
    let bufs: [&Buffer; 8] = [&bq, &bk, &bv, &bdo, &bsel, &bcnt, &blse, &bdot];
    let mut outs: Vec<(Vec<f32>, Vec<f32>, Vec<f32>)> = Vec::new();
    for sg in [4u32, 8] {
        let sc = TileSchedule::metal4_tops(32, 32, sg, false);
        let spec = ops::sparse_hbwd(true, sc);
        let src = emit_metal(&spec).expect("hbwd emit");
        assert!(src.contains("matmul2d"), "sg={sg}: expected tops path");
        let (pipe, stats) =
            compile_audited(&rt, &src, &[], spec.name, spec.name, PipeSpec::default()).unwrap();
        let (bdq, bdk, bdv) = (
            rt.buffer::<f32>(h * sq * d),
            rt.buffer::<f32>(h * sk * d),
            rt.buffer::<f32>(h * sk * d),
        );
        let all: [&Buffer; 11] = [
            bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], &bdq, &bdk, &bdv, bufs[6],
            bufs[7],
        ];
        let l = launch(&spec, &env).unwrap();
        let words = arg_words(&spec, &env, &[scale]).unwrap();
        let grp = MTLSize::new(l.groups[0] as u64, l.groups[1] as u64, 1);
        let thr = MTLSize::new(l.threads as u64, 1, 1);
        let once = || {
            let cmd = rt.queue.new_command_buffer();
            let enc = cmd.new_compute_command_encoder();
            enc.set_compute_pipeline_state(&pipe);
            for (i, b) in all.iter().enumerate() {
                enc.set_buffer(i as u64, Some(*b), 0);
            }
            enc.set_bytes(11, (words.len() * 4) as u64, words.as_ptr().cast());
            enc.dispatch_thread_groups(grp, thr);
            enc.end_encoding();
            cmd.commit();
            cmd.wait_until_completed();
            gpu_seconds(cmd).unwrap_or(0.0)
        };
        for _ in 0..3 {
            let _ = once();
        }
        let mut times: Vec<f64> = (0..10).map(|_| once()).collect();
        times.sort_by(f64::total_cmp);
        let med = times[times.len() / 2];
        eprintln!(
            "HBWD_SWEEP sg={sg} threads={} med={:.3} ms regs={} smem={}B spills={}B",
            l.threads,
            med * 1.0e3,
            stats.regs,
            stats.smem,
            stats.spill_bytes
        );
        outs.push((
            out(&bdq, h * sq * d),
            out(&bdk, h * sk * d),
            out(&bdv, h * sk * d),
        ));
    }
    let (a, b) = (&outs[0], &outs[1]);
    for (name, x, y) in [("dq", &a.0, &b.0), ("dk", &a.1, &b.1), ("dv", &a.2, &b.2)] {
        let mut worst = 0.0f32;
        for (u, w) in x.iter().zip(y) {
            worst = worst.max((u - w).abs() / (1.0 + w.abs()));
        }
        eprintln!("HBWD_SWEEP {name} sg4-vs-sg8 max rel err = {worst:.3e}");
        assert!(worst < 1e-2, "{name} sg divergence {worst}");
    }
    // Interleaved hbwd(sg8) vs sbwd+gsum(sg8): alternating launches so both
    // kernels see the same thermal state; paired medians decide.
    let sc8 = TileSchedule::metal4_tops(32, 32, 8, false);
    let hspec = ops::sparse_hbwd(true, sc8);
    let hsrc = emit_metal(&hspec).expect("hbwd emit");
    let (hpipe, _) =
        compile_audited(&rt, &hsrc, &[], hspec.name, hspec.name, PipeSpec::default()).unwrap();
    let sspec = ops::sparse_sbwd(true, sc8);
    let ssrc = emit_metal(&sspec).expect("sbwd emit");
    assert!(ssrc.contains("REV_MODE 1"), "sbwd rev path not emitted");
    let (spipe, _) =
        compile_audited(&rt, &ssrc, &[], sspec.name, sspec.name, PipeSpec::default()).unwrap();
    let gspec = ops::gqa_sum();
    let gsrc = emit_metal(&gspec).expect("gsum emit");
    let (gpipe, _) =
        compile_audited(&rt, &gsrc, &[], gspec.name, gspec.name, PipeSpec::default()).unwrap();
    let kvb = (sk as u32).div_ceil(bs) as usize;
    let mut counts = vec![0u32; kvb];
    for b in 0..qb {
        for s in 0..3 {
            counts[sel[b * 3 + s] as usize] += 1;
        }
    }
    let mut revoff = vec![0u32; kvb + 1];
    for i in 0..kvb {
        revoff[i + 1] = revoff[i] + counts[i];
    }
    let mut revq = vec![0u32; qb * 3];
    let mut cursor = revoff[..kvb].to_vec();
    for b in 0..qb {
        for s in 0..3 {
            let kv = sel[b * 3 + s] as usize;
            revq[cursor[kv] as usize] = b as u32;
            cursor[kv] += 1;
        }
    }
    let (brevoff, brevq) = (rt.buffer_with(&revoff), rt.buffer_with(&revq));
    let (bdq2, bdk2, bdv2) = (
        rt.buffer::<f32>(h * sq * d),
        rt.buffer::<f32>(h * sk * d),
        rt.buffer::<f32>(h * sk * d),
    );
    let (bdkh, bdvh) = (rt.buffer::<f32>(16 * sk * d), rt.buffer::<f32>(16 * sk * d));
    let (bdkout, bvout) = (rt.buffer::<f32>(sk * d), rt.buffer::<f32>(sk * d));
    let mut env2 = env.to_vec();
    env2.push(("dk_heads", 16));
    env2.push(("q_blkp1", (kvb + 1) as u32));
    env2.push(("rev_len", (qb * 3) as u32));
    let hl = launch(&hspec, &env).unwrap();
    let sl = launch(&sspec, &env2).unwrap();
    let genv = [
        ("outer", 1u32),
        ("reduce", 16u32),
        ("inner", (sk * d) as u32),
    ];
    let gl = launch(&gspec, &genv).unwrap();
    let hw = arg_words(&hspec, &env, &[scale]).unwrap();
    let sw = arg_words(&sspec, &env2, &[scale]).unwrap();
    let gw = arg_words(&gspec, &genv, &[]).unwrap();
    let hbufs: [&Buffer; 11] = [
        bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], &bdq2, &bdk2, &bdv2, bufs[6], bufs[7],
    ];
    let sbufs: [&Buffer; 13] = [
        bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], &bdq2, &bdkh, &bdvh, bufs[6],
        bufs[7], &brevoff, &brevq,
    ];
    let gbufs: [&Buffer; 4] = [&bdkh, &bdvh, &bdkout, &bvout];
    let fire = |pipe: &metal::ComputePipelineState,
                l: ::msl::metal::Launch,
                words: &[u32],
                all: &[&Buffer]|
     -> f64 {
        let cmd = rt.queue.new_command_buffer();
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(pipe);
        for (i, b) in all.iter().enumerate() {
            enc.set_buffer(i as u64, Some(*b), 0);
        }
        enc.set_bytes(
            all.len() as u64,
            (words.len() * 4) as u64,
            words.as_ptr().cast(),
        );
        enc.dispatch_thread_groups(
            MTLSize::new(l.groups[0] as u64, l.groups[1] as u64, l.groups[2] as u64),
            MTLSize::new(l.threads as u64, 1, 1),
        );
        enc.end_encoding();
        cmd.commit();
        cmd.wait_until_completed();
        gpu_seconds(cmd).unwrap_or(0.0)
    };
    for _ in 0..3 {
        let _ = fire(&hpipe, hl, &hw, &hbufs);
        let _ = fire(&spipe, sl, &sw, &sbufs);
        let _ = fire(&gpipe, gl, &gw, &gbufs);
    }
    let mut ht: Vec<f64> = Vec::new();
    let mut st: Vec<f64> = Vec::new();
    for _ in 0..10 {
        ht.push(fire(&hpipe, hl, &hw, &hbufs));
        let one = fire(&spipe, sl, &sw, &sbufs) + fire(&gpipe, gl, &gw, &gbufs);
        st.push(one);
    }
    let medof = |v: &mut Vec<f64>| {
        v.sort_by(f64::total_cmp);
        v[v.len() / 2]
    };
    let (mh, ms) = (medof(&mut ht), medof(&mut st));
    eprintln!(
        "HBWD_INTERLEAVED hbwd_sg8 med={:.3} ms sbwd_gsum_sg8 med={:.3} ms ratio={:.3}",
        mh * 1.0e3,
        ms * 1.0e3,
        ms / mh
    );
}

/// Production-shape `sparse_lse` simdgroup sweep (sg=4 vs sg=8).
#[test]
#[ignore = "Manual live-GPU lse sg sweep; run with -- --ignored --nocapture"]
fn test_lsesweep() {
    let Ok(rt) = Runtime::shared() else { return };
    let (h, kvh, sq, sk, d, bs, selk) =
        (8usize, 1usize, 4096usize, 4096usize, 64usize, 64u32, 3u32);
    let qb = (sq as u32).div_ceil(bs) as usize;
    let env = [
        ("heads", h as u32),
        ("kv_heads", kvh as u32),
        ("seq_q", sq as u32),
        ("seq_kv", sk as u32),
        ("head_dim", d as u32),
        ("block_size", bs),
        ("sel_k", selk),
        ("q_blocks", qb as u32),
    ];
    let mut sel = vec![0u32; qb * selk as usize];
    for b in 0..qb {
        sel[b * 3] = 0;
        sel[b * 3 + 1] = ((b / 2) % qb) as u32;
        sel[b * 3 + 2] = b as u32;
    }
    let cnt = vec![3u32; qb];
    let scale = 1.0f32 / (d as f32).sqrt();
    let q = rnd(h * sq * d, 701);
    let k = rnd(kvh * sk * d, 702);
    let v = rnd(kvh * sk * d, 703);
    let (bq, bk, bv) = (rt.buffer_with(&q), rt.buffer_with(&k), rt.buffer_with(&v));
    let (bsel, bcnt) = (rt.buffer_with(&sel), rt.buffer_with(&cnt));
    let mut outs: Vec<(Vec<f32>, Vec<f32>)> = Vec::new();
    for sg in [4u32, 8] {
        let sc = TileSchedule::metal4_tops(32, 32, sg, false);
        let spec = ops::sparse_lse(true, sc);
        let src = emit_metal(&spec).expect("lse emit");
        let (pipe, stats) =
            compile_audited(&rt, &src, &[], spec.name, spec.name, PipeSpec::default()).unwrap();
        let (bo, blse) = (rt.buffer::<f32>(h * sq * d), rt.buffer::<f32>(h * sq));
        let all: [&Buffer; 7] = [&bq, &bk, &bv, &bsel, &bcnt, &bo, &blse];
        let l = launch(&spec, &env).unwrap();
        let words = arg_words(&spec, &env, &[scale]).unwrap();
        let grp = MTLSize::new(l.groups[0] as u64, l.groups[1] as u64, 1);
        let thr = MTLSize::new(l.threads as u64, 1, 1);
        let once = || {
            let cmd = rt.queue.new_command_buffer();
            let enc = cmd.new_compute_command_encoder();
            enc.set_compute_pipeline_state(&pipe);
            for (i, b) in all.iter().enumerate() {
                enc.set_buffer(i as u64, Some(*b), 0);
            }
            enc.set_bytes(7, (words.len() * 4) as u64, words.as_ptr().cast());
            enc.dispatch_thread_groups(grp, thr);
            enc.end_encoding();
            cmd.commit();
            cmd.wait_until_completed();
            gpu_seconds(cmd).unwrap_or(0.0)
        };
        for _ in 0..3 {
            let _ = once();
        }
        let mut times: Vec<f64> = (0..10).map(|_| once()).collect();
        times.sort_by(f64::total_cmp);
        let med = times[times.len() / 2];
        eprintln!(
            "LSE_SWEEP sg={sg} threads={} med={:.3} ms regs={} smem={}B spills={}B tops={}",
            l.threads,
            med * 1.0e3,
            stats.regs,
            stats.smem,
            stats.spill_bytes,
            src.contains("matmul2d")
        );
        outs.push((out(&bo, h * sq * d), out(&blse, h * sq)));
    }
    for (name, x, y) in [
        ("out", &outs[0].0, &outs[1].0),
        ("lse", &outs[0].1, &outs[1].1),
    ] {
        let mut worst = 0.0f32;
        for (u, w) in x.iter().zip(y) {
            worst = worst.max((u - w).abs() / (1.0 + w.abs()));
        }
        eprintln!("LSE_SWEEP {name} sg4-vs-sg8 max rel err = {worst:.3e}");
    }
}

#[test]
fn test_syrk() {
    use crate::ir_metal::encode_bf16;
    let rt = Runtime::shared().expect("Metal runtime");
    for n in [128u32, 144, 512] {
        let env = [("batch", 2), ("m", n), ("n", n), ("k", n)];
        let count = (2 * n * n) as usize;
        let x: Vec<_> = rnd(count, 106)
            .iter()
            .map(|v| encode_bf16(v * 0.05))
            .collect();
        let mut input = rt.buffer_with(&x);
        for tb in [true, false] {
            let mut spec = ops::bgemm_bf16(
                false,
                tb,
                false,
                TileSchedule::metal4_tops(64, 128, 8, false),
            );
            spec.bufs[2].dtype = DType::Bf16;
            let reference = rt.buffer::<u16>(count);
            let actual = rt.buffer::<u16>(count);
            run(&spec, &env, &[], &[&input, &input, &reference]).unwrap();
            spec.schedule = TileSchedule::metal4_tops(64, 64, 8, false)
                .with_hint(::uop::uop::OpHint::Symmetric);
            assert!(emit_metal(&spec).unwrap().contains("m0 < n0"));
            run(&spec, &env, &[], &[&input, &input, &actual]).unwrap();
            let a = buffer_slice::<u16>(&actual, count).unwrap();
            let b = buffer_slice::<u16>(&reference, count).unwrap();
            assert!(a.iter().any(|&v| v != 0));
            assert!(
                a == b,
                "n={n} trans_b={tb} first mismatch {:?}",
                a.iter().zip(b).position(|(u, v)| u != v)
            );
            input = actual;
        }
    }
}

#[test]
fn test_bfokey() {
    use crate::ir_metal::metal_schedule;
    let base = TileSchedule::metal4_tops(64, 128, 8, false);
    for tb in [false, true] {
        let mut spec = ops::bgemm_bf16(false, tb, false, base);
        let fixed = TileSchedule { bk: 32, ..base };
        assert_eq!(metal_schedule(&spec, fixed), fixed);
        spec.bufs[2].dtype = DType::Bf16;
        let expected = emit_metal(&spec).unwrap();
        assert!(expected.contains("matmul2d"));
        for bk in [0, 16, 32, 64, 128] {
            for load_latency in [0, 2, 4, 6] {
                spec.schedule = TileSchedule {
                    bk,
                    load_latency,
                    ..base
                };
                assert_eq!(metal_schedule(&spec, spec.schedule), base);
                assert_eq!(emit_metal(&spec).unwrap(), expected);
            }
        }
        let simd = TileSchedule {
            use_tensorops: false,
            ..fixed
        };
        assert_eq!(metal_schedule(&spec, simd), simd);
    }
}

/// Production-shape batched BF16 GEMM tile/simdgroup sweep.
#[test]
#[ignore = "Manual live-GPU gemm tile sweep; run with -- --ignored --nocapture"]
fn test_gemmsweep() {
    gemm_sweep(false);
}

#[test]
#[ignore = "Manual BF16 output tile sweep"]
fn test_bfosweep() {
    gemm_sweep(true);
}

fn gemm_sweep(bfo: bool) {
    use crate::ir_metal::encode_bf16;
    let rt = Runtime::shared().expect("Metal runtime");
    let cfgs: [(u32, u32, u32, u32); 10] = [
        (64, 128, 8, 0),
        (32, 32, 1, 0),
        (32, 32, 4, 0),
        (32, 64, 4, 0),
        (64, 64, 4, 0),
        (64, 64, 8, 0),
        (128, 128, 8, 0),
        (32, 32, 8, 0),
        (64, 128, 8, 32),
        (32, 64, 4, 32),
    ];
    let shapes = [(64u32, 512u32, 512u32, 512u32), (64, 288, 512, 512)];
    for &(batch, m, n, k) in &shapes {
        let env = [("batch", batch), ("m", m), ("n", n), ("k", k)];
        let total = (batch * m * k) as usize;
        let lhs: Vec<u16> = rnd(total, 801)
            .iter()
            .map(|x| encode_bf16(x * 0.05))
            .collect();
        let rhs: Vec<u16> = rnd((batch * k * n) as usize, 802)
            .iter()
            .map(|x| encode_bf16(x * 0.05))
            .collect();
        let (ba, bb) = (rt.buffer_with(&lhs), rt.buffer_with(&rhs));
        let bc = rt.buffer::<f32>((batch * m * n) as usize);
        let mut reference: Option<Vec<f32>> = None;
        let base = if m == 512 {
            (64, 128, 8, 0)
        } else {
            (32, 64, 4, 0)
        };
        let candidate = if m == 512 {
            (128, 64, 8, 0)
        } else {
            (32, 32, 1, 0)
        };
        let trials = [base, candidate, candidate, base];
        let mut bits = None;
        let configs = if bfo { &trials[..] } else { &cfgs[..] };
        for &(bm, bn, sg, bk) in configs {
            let mut sc = TileSchedule::metal4_tops(bm, bn, sg, false);
            sc.bk = bk;
            let mut spec = ops::bgemm_bf16(false, false, false, sc);
            if bfo {
                spec.bufs[2].dtype = DType::Bf16;
                spec.name = "bgemm_nn_bfo";
            }
            let src = emit_metal(&spec).expect("gemm emit");
            let (pipe, stats) =
                match compile_audited(&rt, &src, &[], spec.name, spec.name, PipeSpec::default()) {
                    Ok(x) => x,
                    Err(e) => {
                        eprintln!("GEMM_SWEEP m={m} cfg={bm}x{bn}/sg{sg}/bk{bk} compile err {e:?}");
                        assert!(!bfo, "BF16 compile failed");
                        continue;
                    }
                };
            if stats.spill_bytes > 0 {
                eprintln!(
                    "GEMM_SWEEP m={m} cfg={bm}x{bn}/sg{sg}/bk{bk} spills={}B regs={}",
                    stats.spill_bytes, stats.regs
                );
                assert!(!bfo, "BF16 spill");
                continue;
            }
            let l = launch(&spec, &env).unwrap();
            let words = arg_words(&spec, &env, &[]).unwrap();
            let grp = MTLSize::new(l.groups[0] as u64, l.groups[1] as u64, l.groups[2] as u64);
            let thr = MTLSize::new(l.threads as u64, 1, 1);
            let all: [&Buffer; 3] = [&ba, &bb, &bc];
            let once = || {
                let cmd = rt.queue.new_command_buffer();
                let enc = cmd.new_compute_command_encoder();
                enc.set_compute_pipeline_state(&pipe);
                for (i, b) in all.iter().enumerate() {
                    enc.set_buffer(i as u64, Some(*b), 0);
                }
                enc.set_bytes(3, (words.len() * 4) as u64, words.as_ptr().cast());
                enc.dispatch_thread_groups(grp, thr);
                enc.end_encoding();
                cmd.commit();
                cmd.wait_until_completed();
                gpu_seconds(cmd).unwrap_or(0.0)
            };
            for _ in 0..3 {
                let _ = once();
            }
            let mut times: Vec<f64> = (0..if bfo { 21 } else { 7 }).map(|_| once()).collect();
            times.sort_by(f64::total_cmp);
            let med = times[times.len() / 2];
            let flops = 2.0 * f64::from(batch) * f64::from(m) * f64::from(n) * f64::from(k);
            eprintln!(
                "GEMM_SWEEP b={batch} m={m} n={n} k={k} cfg={bm}x{bn}/sg{sg}/bk{bk} med={:.3} ms {:.2} TF/s regs={} smem={}B tops={}",
                med * 1.0e3,
                flops / (med * 1.0e12),
                stats.regs,
                stats.smem,
                src.contains("matmul2d")
            );
            let count = (batch * m * n) as usize;
            if bfo {
                assert!(med.is_finite() && med > 0.0);
                let got = buffer_slice::<u16>(&bc, count).unwrap();
                if let Some(want) = &bits {
                    assert!(got == Vec::as_slice(want), "BF16 output mismatch");
                } else {
                    assert!(got.iter().all(|&v| v & 0x7f80 != 0x7f80));
                    bits = Some(got.to_vec());
                }
                continue;
            }
            let got = out(&bc, count);
            if (bm, bn, sg) == (64, 128, 8) && bk == 0 {
                let mut sets: Vec<(Buffer, Buffer)> = vec![(ba.clone(), bb.clone())];
                for s in 0..3 {
                    let lx: Vec<u16> = rnd(total, 810 + s)
                        .iter()
                        .map(|x| encode_bf16(x * 0.05))
                        .collect();
                    let rx: Vec<u16> = rnd((batch * k * n) as usize, 820 + s)
                        .iter()
                        .map(|x| encode_bf16(x * 0.05))
                        .collect();
                    sets.push((rt.buffer_with(&lx), rt.buffer_with(&rx)));
                }
                let mut rtimes: Vec<f64> = Vec::new();
                for i in 0..12 {
                    let set = &sets[i % sets.len()];
                    let cmd = rt.queue.new_command_buffer();
                    let enc = cmd.new_compute_command_encoder();
                    enc.set_compute_pipeline_state(&pipe);
                    enc.set_buffer(0, Some(&set.0), 0);
                    enc.set_buffer(1, Some(&set.1), 0);
                    enc.set_buffer(2, Some(&bc), 0);
                    enc.set_bytes(3, (words.len() * 4) as u64, words.as_ptr().cast());
                    enc.dispatch_thread_groups(grp, thr);
                    enc.end_encoding();
                    cmd.commit();
                    cmd.wait_until_completed();
                    rtimes.push(gpu_seconds(cmd).unwrap_or(0.0));
                }
                rtimes.sort_by(f64::total_cmp);
                let rmed = rtimes[rtimes.len() / 2];
                eprintln!(
                    "GEMM_SWEEP m={m} cfg=64x128/sg8/bk0 ROT4 med={:.3} ms {:.2} TF/s",
                    rmed * 1.0e3,
                    flops / (rmed * 1.0e12)
                );
            }
            match &reference {
                None => reference = Some(got),
                Some(want) => {
                    let mut worst = 0.0f32;
                    for (u, w) in got.iter().zip(want) {
                        worst = worst.max((u - w).abs() / (1.0 + w.abs()));
                    }
                    eprintln!(
                        "GEMM_SWEEP m={m} cfg={bm}x{bn}/sg{sg}/bk{bk} vs first max rel err = {worst:.3e}"
                    );
                }
            }
        }
    }
}

#[test]
#[ignore = "Manual live-GPU TileGraph vs gemm_tops throughput benchmark; run with -- --ignored --nocapture"]
fn test_tilebench() {
    use crate::ir_metal::{encode_bf16, encode_f16};
    use ::msl::tile::emit_metal as emit_tg_metal;
    use ::tiles::tile::{TileTarget, gemm_graph};
    let Ok(rt) = Runtime::shared() else { return };
    let m4_8 = TileTarget::Metal4 {
        simdgroups: 8,
        sram_bytes: 32 * 1024,
    };
    let p_dummy = [0.0f32; 4];
    for (m, dt, iters) in [
        (1024usize, DType::F16, 25usize),
        (1024, DType::Bf16, 25),
        (2048, DType::F16, 10),
    ] {
        let g = gemm_graph(m4_8, 64, 64, 32, dt, false, false);
        let mt = emit_tg_metal(
            &g,
            m4_8,
            &[("m", m as u32), ("n", m as u32), ("k", m as u32)],
        )
        .unwrap();
        let (pipe, st) =
            compile_audited(&rt, &mt.msl, &[], &mt.name, &mt.name, PipeSpec::default()).unwrap();
        let a_f = rnd(m * m, 501);
        let b_f = rnd(m * m, 502);
        let enc_u16 = |xs: &[f32]| -> Vec<u16> {
            match dt {
                DType::F16 => xs.iter().map(|&v| encode_f16(v * 0.25)).collect(),
                _ => xs.iter().map(|&v| encode_bf16(v * 0.25)).collect(),
            }
        };
        let (ba, bb) = (
            rt.buffer_with(&enc_u16(&a_f)),
            rt.buffer_with(&enc_u16(&b_f)),
        );
        let bc = rt.buffer::<f32>(m * m);
        let grp = MTLSize::new(mt.groups[0] as u64, mt.groups[1] as u64, 1);
        let thr = MTLSize::new(mt.threads as u64, 1, 1);
        let run_once = || {
            let cmd = rt.queue.new_command_buffer();
            let enc = cmd.new_compute_command_encoder();
            enc.set_compute_pipeline_state(&pipe);
            enc.set_buffer(0, Some(&ba), 0);
            enc.set_buffer(1, Some(&bb), 0);
            enc.set_buffer(2, Some(&bc), 0);
            enc.set_bytes(3, 16, p_dummy.as_ptr().cast());
            enc.dispatch_thread_groups(grp, thr);
            enc.end_encoding();
            cmd.commit();
            cmd.wait_until_completed();
            gpu_seconds(cmd).unwrap_or(0.0)
        };
        for _ in 0..5 {
            let _ = run_once();
        }
        let mut times: Vec<f64> = (0..iters).map(|_| run_once()).collect();
        times.sort_by(f64::total_cmp);
        let med = times[times.len() / 2];
        let tf = (2.0 * (m as f64).powi(3)) / (med * 1.0e12);
        eprintln!(
            "TILEGRAPH_M4 {dt:?}->F32 m=n=k={m} bm=64 bn=64 bk=32 sg=8: {:.3} ms ({tf:.2} TFLOP/s) regs={} smem={}B spills={}B",
            med * 1.0e3,
            st.regs,
            st.smem,
            st.spill_bytes
        );
    }
}
