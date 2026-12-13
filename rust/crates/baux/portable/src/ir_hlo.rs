//! Cross-backend StableHLO parity tests for `baux::ir::hlo` (CPU, TVM, IREE).
//!
//! Every pattern is emitted, checked structurally, then compiled and run on
//! whichever of IREE (`BAUX_IREE_COMPILE` or a local `buck-out` build) and TVM
//! (`BAUX_MLIR_IMPORTER`) exist, and compared with a plain Rust reference.

use std::path::{Path, PathBuf};
use std::process::Command;

use super::{Executable, Tensor, TvmExecutable, TvmTensor};
use baux_ir::hlo::emit_hlo;
use baux_ir::{
    Access, AttnMask, BinOp, BufParam, DType, Dim, Expr, KernelSpec, Pattern, ReduceOp,
    ScalarParam, Shape, TileSchedule, UnOp,
};

const SYM: fn(&'static str) -> Dim = Dim::Sym;

/// One input tensor: logical shape, dtype name, raw bytes.
struct Input {
    shape: Vec<usize>,
    dtype: &'static str,
    bytes: Vec<u8>,
}

fn real(shape: &[usize], vals: &[f32]) -> Input {
    Input {
        shape: shape.to_vec(),
        dtype: "float32",
        bytes: vals.iter().flat_map(|x| x.to_ne_bytes()).collect(),
    }
}

fn index(shape: &[usize], vals: &[i32]) -> Input {
    Input {
        shape: shape.to_vec(),
        dtype: "int32",
        bytes: vals.iter().flat_map(|x| x.to_ne_bytes()).collect(),
    }
}

fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_ne_bytes(c.try_into().unwrap()))
        .collect()
}

fn close(label: &str, actual: &[f32], expected: &[f32], tol: f32) {
    assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
    for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (a - e).abs() <= tol * (1.0 + e.abs()),
            "{label}[{i}]: actual={a} expected={e}"
        );
    }
}

fn buf(name: &'static str, shape: Shape, access: Access) -> BufParam {
    BufParam {
        name,
        dtype: DType::F32,
        shape,
        access,
    }
}

fn ibuf(name: &'static str, shape: Shape) -> BufParam {
    BufParam {
        name,
        dtype: DType::I32,
        shape,
        access: Access::Read,
    }
}

fn scalar(name: &'static str) -> ScalarParam {
    ScalarParam {
        name,
        dtype: DType::F32,
    }
}

fn shape_dims(shape: Shape, out: &mut Vec<&'static str>) {
    let mut push = |d: Dim| {
        if let Dim::Sym(s) = d {
            if !out.contains(&s) {
                out.push(s);
            }
        }
    };
    match shape {
        Shape::Scalar => {}
        Shape::Vec(d) => push(d),
        Shape::Mat(a, b) => {
            push(a);
            push(b);
        }
        Shape::BatchedMat(a, b, c) => {
            push(a);
            push(b);
            push(c);
        }
    }
}

fn spec(
    name: &'static str,
    bufs: Vec<BufParam>,
    scalars: Vec<ScalarParam>,
    pattern: Pattern,
) -> KernelSpec {
    let mut dims = Vec::new();
    for b in &bufs {
        shape_dims(b.shape, &mut dims);
    }
    KernelSpec {
        name,
        dims,
        bufs,
        scalars,
        schedule: TileSchedule::default(),
        pattern,
    }
}

fn iree_compiler() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("BAUX_IREE_COMPILE") {
        return Some(PathBuf::from(p));
    }
    let tail =
        "admin/buck2/iree/__compiler-wheel__/compiler-wheel/iree/compiler/_mlir_libs/iree-compile";
    let mut starts = vec![std::env::current_dir().ok()?];
    starts.extend(std::env::current_exe().ok());
    for start in starts {
        for dir in start.ancestors() {
            let Ok(entries) = std::fs::read_dir(dir.join("buck-out/dev/art/root")) else {
                continue;
            };
            for entry in entries.flatten() {
                let tool = entry.path().join(tail);
                if tool.is_file() {
                    return Some(tool);
                }
            }
        }
    }
    None
}

fn run_tvm(hlo: &str, inputs: &[Input]) -> Option<Vec<Vec<f32>>> {
    let importer = std::env::var_os("BAUX_MLIR_IMPORTER")?;
    let exe = TvmExecutable::compile(hlo, "main", Path::new(&importer)).unwrap();
    let tensors: Vec<TvmTensor> = inputs
        .iter()
        .map(|i| TvmTensor::put(Tensor::new(i.shape.clone(), i.dtype).unwrap(), &i.bytes).unwrap())
        .collect();
    let refs: Vec<&TvmTensor> = tensors.iter().collect();
    let outs = exe.run(&refs).unwrap();
    Some(outs.iter().map(|t| floats(&t.read().unwrap())).collect())
}

fn run_iree(
    name: &str,
    hlo: &str,
    target: (&str, &str),
    inputs: &[Input],
    out_shapes: &[Vec<usize>],
) -> Option<Vec<Vec<f32>>> {
    let compiler = iree_compiler()?;
    let (device, backend) = target;
    let tmp = tempfile::tempdir().unwrap();
    let mlir = tmp.path().join(format!("{name}.mlir"));
    let vmfb = tmp.path().join(format!("{name}-{device}.vmfb"));
    std::fs::write(&mlir, hlo).unwrap();
    let out = Command::new(&compiler)
        .args([
            mlir.to_str().unwrap(),
            "-o",
            vmfb.to_str().unwrap(),
            "--iree-input-type=stablehlo",
            &format!("--iree-hal-target-backends={backend}"),
            "--iree-metal-compile-to-metallib=false",
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "iree-compile failed for {name} on {backend}:\n{}\n{hlo}",
        String::from_utf8_lossy(&out.stderr)
    );
    let bytecode = std::fs::read(&vmfb).unwrap();
    let specs: Vec<Tensor> = inputs
        .iter()
        .map(|i| Tensor::new(i.shape.clone(), i.dtype).unwrap())
        .collect();
    let outs: Vec<Tensor> = out_shapes
        .iter()
        .map(|s| Tensor::new(s.clone(), "float32").unwrap())
        .collect();
    eprintln!("ir_hlo {name}: iree-compile ok for {backend}");
    let exe = match Executable::load(
        &bytecode,
        &format!("{name}.main"),
        device,
        specs.clone(),
        outs,
    ) {
        Ok(exe) => exe,
        Err(err) => {
            eprintln!(
                "ir_hlo {name}: iree runtime unavailable on {device} ({err:.60}); compile-only"
            );
            return None;
        }
    };
    let bufs: Vec<_> = specs
        .into_iter()
        .zip(inputs)
        .map(|(s, i)| exe.put(s, &i.bytes).unwrap())
        .collect();
    let res = exe.run(&bufs).unwrap();
    Some(res.iter().map(|b| floats(&b.read().unwrap())).collect())
}

/// Emits `spec`, checks MLIR structure, and compares every available backend
/// against `expected` (one vector per result).
fn check(
    spec: &KernelSpec,
    env: &[(&str, u32)],
    inputs: &[Input],
    expected: &[Vec<f32>],
    needles: &[&str],
) {
    let name = spec.name;
    let hlo = emit_hlo(spec, env).unwrap();
    assert!(
        hlo.starts_with(&format!("module @{name} {{\n  func.func @main(")),
        "{hlo}"
    );
    assert!(hlo.ends_with("  }\n}\n"), "{hlo}");
    assert_eq!(hlo.matches('{').count(), hlo.matches('}').count(), "{hlo}");
    assert_eq!(hlo.matches('(').count(), hlo.matches(')').count(), "{hlo}");
    for n in needles {
        assert!(hlo.contains(n), "{name}: missing `{n}` in\n{hlo}");
    }
    let mut ran = 0;
    if let Some(outs) = run_tvm(&hlo, inputs) {
        for (k, e) in expected.iter().enumerate() {
            close(&format!("tvm {name} out{k}"), &outs[k], e, 1e-4);
        }
        ran += 1;
    }
    for target in [("cpu", "llvm-cpu"), ("metal", "metal-spirv")] {
        let flat = out_dims(spec, env);
        if let Some(outs) = run_iree(name, &hlo, target, inputs, &flat) {
            for (k, e) in expected.iter().enumerate() {
                close(
                    &format!("iree-{} {name} out{k}", target.0),
                    &outs[k],
                    e,
                    1e-4,
                );
            }
            ran += 1;
        }
    }
    eprintln!(
        "ir_hlo {name}: {} bytes of MLIR, {ran} executing backend(s)",
        hlo.len()
    );
}

/// Result shapes in store order, recovered from the emitted signature.
fn out_dims(spec: &KernelSpec, env: &[(&str, u32)]) -> Vec<Vec<usize>> {
    let hlo = emit_hlo(spec, env).unwrap();
    let sig = hlo.lines().nth(1).unwrap();
    let outs = sig.split("-> (").nth(1).unwrap().trim_end_matches(") {");
    outs.split("tensor<")
        .skip(1)
        .map(|t| {
            let body = t.split('>').next().unwrap();
            let mut parts: Vec<&str> = body.split('x').collect();
            parts.pop();
            parts.iter().map(|d| d.parse().unwrap()).collect()
        })
        .collect()
}

#[test]
fn map_parity() {
    let (rows, cols) = (2usize, 3usize);
    let x = [0.5_f32, -1.5, 2.0, -0.25, 4.0, -9.0];
    let a = 1.5_f32;
    let sel = Expr::sel(
        Expr::bin(BinOp::Sub, Expr::Col, Expr::c(1.0)),
        Expr::un(UnOp::Sqrt, Expr::un(UnOp::Abs, Expr::buf(0))),
        Expr::un(UnOp::Neg, Expr::buf(0)),
    );
    let body = Expr::add(
        Expr::fma(sel, Expr::param(0), Expr::IsDiag),
        Expr::mul(Expr::Idx, Expr::c(0.5)),
    );
    let tail = Expr::bin(
        BinOp::Min,
        Expr::un(UnOp::Tanh, Expr::mul(Expr::Row, Expr::buf(0))),
        Expr::div(
            Expr::un(UnOp::Exp, Expr::buf(0)),
            Expr::un(UnOp::Rsqrt, Expr::c(4.0)),
        ),
    );
    let tail = Expr::add(
        tail,
        Expr::un(
            UnOp::Log,
            Expr::add(Expr::c(2.0), Expr::un(UnOp::Abs, Expr::buf(0))),
        ),
    );
    let mat = Shape::Mat(SYM("rows"), SYM("cols"));
    let k = spec(
        "map",
        vec![
            buf("x", mat, Access::Read),
            buf("y", mat, Access::Write),
            buf("z", mat, Access::Write),
        ],
        vec![scalar("a")],
        Pattern::Map {
            rows: SYM("rows"),
            cols: SYM("cols"),
            stores: vec![(1, body), (2, tail)],
        },
    );
    let (mut y, mut z) = (vec![], vec![]);
    for r in 0..rows {
        for c in 0..cols {
            let v = x[r * cols + c];
            let sel = if c as f32 - 1.0 > 0.0 {
                v.abs().sqrt()
            } else {
                -v
            };
            let diag = if r == c { 1.0 } else { 0.0 };
            y.push(sel * a + diag + (r * cols + c) as f32 * 0.5);
            let lhs = (r as f32 * v).tanh().min(v.exp() / (1.0 / 4.0_f32.sqrt()));
            z.push(lhs + (2.0 + v.abs()).ln());
        }
    }
    let env = [("rows", 2), ("cols", 3)];
    check(
        &k,
        &env,
        &[real(&[rows, cols], &x), real(&[], &[a])],
        &[y, z],
        &[
            "stablehlo.iota",
            "stablehlo.select",
            "stablehlo.rsqrt",
            "stablehlo.tanh",
            "stablehlo.log",
            "stablehlo.exponential",
            "stablehlo.sqrt",
            "stablehlo.negate",
            "stablehlo.abs",
            "stablehlo.minimum",
            "stablehlo.broadcast_in_dim",
        ],
    );
    assert!(
        emit_hlo(&k, &[("rows", 2)])
            .unwrap_err()
            .contains("unresolved")
    );
}

#[test]
fn reduce_parity() {
    let (rows, cols) = (3usize, 4usize);
    let x: Vec<f32> = (0..12).map(|i| ((i * 7 % 11) as f32 - 5.0) * 0.4).collect();
    for (op, tag) in [
        (ReduceOp::Max, "maximum"),
        (ReduceOp::Sum, "add"),
        (ReduceOp::Min, "minimum"),
    ] {
        let mat = Shape::Mat(SYM("rows"), SYM("cols"));
        let post = vec![
            (
                2,
                Expr::un(UnOp::Exp, Expr::sub(Expr::buf(0), Expr::RedVal)),
            ),
            (3, Expr::mul(Expr::RedVal, Expr::c(2.0))),
        ];
        let k = spec(
            "reduce",
            vec![
                buf("x", mat, Access::Read),
                buf("r", Shape::Vec(SYM("rows")), Access::Write),
                buf("z", mat, Access::Write),
                buf("d", Shape::Vec(SYM("rows")), Access::Write),
            ],
            vec![],
            Pattern::RowReduce {
                rows: SYM("rows"),
                cols: SYM("cols"),
                op,
                map_in: Expr::buf(0),
                out_buf: 1,
                post,
            },
        );
        let (mut r, mut z, mut d) = (vec![], vec![], vec![]);
        for i in 0..rows {
            let row = &x[i * cols..(i + 1) * cols];
            let v = match op {
                ReduceOp::Max => row.iter().copied().fold(f32::MIN, f32::max),
                ReduceOp::Min => row.iter().copied().fold(f32::MAX, f32::min),
                ReduceOp::Sum => row.iter().sum(),
            };
            r.push(v);
            d.push(v * 2.0);
            z.extend(row.iter().map(|e| (e - v).exp()));
        }
        let env = [("rows", 3), ("cols", 4)];
        let across = format!("applies stablehlo.{tag} across dimensions = [1]");
        check(
            &k,
            &env,
            &[real(&[rows, cols], &x)],
            &[r, z, d],
            &[&across, "stablehlo.reduce(", "stablehlo.broadcast_in_dim"],
        );
    }
}

#[test]
fn gemm_parity() {
    let (bt, m, n, k) = (2usize, 2usize, 3usize, 4usize);
    let a: Vec<f32> = (0..bt * k * m)
        .map(|i| (i % 5) as f32 * 0.5 - 1.0)
        .collect();
    let b: Vec<f32> = (0..bt * n * k)
        .map(|i| (i % 7) as f32 * 0.25 - 0.5)
        .collect();
    let c0: Vec<f32> = (0..bt * m * n).map(|i| i as f32 * 0.1).collect();
    let alpha = 0.75_f32;
    for (ta, tb, accum, al) in [
        (true, true, true, Some(0)),
        (false, false, false, None),
        (true, false, false, Some(0)),
        (false, true, true, None),
    ] {
        let adim = if ta {
            (SYM("k"), SYM("m"))
        } else {
            (SYM("m"), SYM("k"))
        };
        let bdim = if tb {
            (SYM("n"), SYM("k"))
        } else {
            (SYM("k"), SYM("n"))
        };
        let abuf = Shape::BatchedMat(SYM("b"), adim.0, adim.1);
        let bbuf = Shape::BatchedMat(SYM("b"), bdim.0, bdim.1);
        let cshape = Shape::BatchedMat(SYM("b"), SYM("m"), SYM("n"));
        let access = if accum {
            Access::ReadWrite
        } else {
            Access::Write
        };
        let kern = spec(
            "gemm",
            vec![
                buf("a", abuf, Access::Read),
                buf("b", bbuf, Access::Read),
                buf("c", cshape, access),
            ],
            if al.is_some() {
                vec![scalar("alpha")]
            } else {
                vec![]
            },
            Pattern::Gemm {
                m: SYM("m"),
                n: SYM("n"),
                k: SYM("k"),
                batch: SYM("b"),
                trans_a: ta,
                trans_b: tb,
                accum,
                a_buf: 0,
                b_buf: 1,
                c_buf: 2,
                alpha_param: al,
                epilogue: None,
            },
        );
        let mut c = vec![0.0_f32; bt * m * n];
        for q in 0..bt {
            for i in 0..m {
                for j in 0..n {
                    let mut s = 0.0;
                    for l in 0..k {
                        let av = if ta {
                            a[(q * k + l) * m + i]
                        } else {
                            a[(q * m + i) * k + l]
                        };
                        let bv = if tb {
                            b[(q * n + j) * k + l]
                        } else {
                            b[(q * k + l) * n + j]
                        };
                        s += av * bv;
                    }
                    let at = (q * m + i) * n + j;
                    c[at] = s * al.map_or(1.0, |_| alpha) + if accum { c0[at] } else { 0.0 };
                }
            }
        }
        let env = [("b", 2), ("m", 2), ("n", 3), ("k", 4)];
        let mut inputs = vec![
            real(&[bt, if ta { k } else { m }, if ta { m } else { k }], &a),
            real(&[bt, if tb { n } else { k }, if tb { k } else { n }], &b),
        ];
        if accum {
            inputs.push(real(&[bt, m, n], &c0));
        }
        if al.is_some() {
            inputs.push(real(&[], &[alpha]));
        }
        let lhs = if ta { "[1]" } else { "[2]" };
        let rhs = if tb { "[2]" } else { "[1]" };
        let dims = format!("batching_dims = [0] x [0], contracting_dims = {lhs} x {rhs}");
        check(
            &kern,
            &env,
            &inputs,
            &[c],
            &["stablehlo.dot_general", &dims],
        );
    }
}

#[test]
fn csr_parity() {
    let (slots, width, vocab, nr) = (2usize, 3usize, 5usize, 4usize);
    let src: Vec<f32> = (0..nr * width).map(|i| i as f32 * 0.5 - 2.0).collect();
    let rows = [2, 0, 3, 1, 2];
    let (off, cnt, uniq) = ([0, 2], [2, 3], [4, 1]);
    let dst0: Vec<f32> = (0..width * vocab).map(|i| i as f32 * 0.1).collect();
    let scale = 0.5_f32;
    let mut dst = dst0.clone();
    for s in 0..slots {
        for r in 0..width {
            let sum: f32 = (off[s]..off[s] + cnt[s])
                .map(|p| src[rows[p as usize] as usize * width + r])
                .sum();
            dst[r * vocab + uniq[s] as usize] += scale * sum;
        }
    }
    let k = spec(
        "csr",
        vec![
            buf("dst", Shape::Mat(SYM("w"), SYM("v")), Access::ReadWrite),
            ibuf("uniq", Shape::Vec(SYM("s"))),
            buf("src", Shape::Mat(Dim::Lit(4), SYM("w")), Access::Read),
            ibuf("off", Shape::Vec(SYM("s"))),
            ibuf("cnt", Shape::Vec(SYM("s"))),
            ibuf("rows", Shape::Vec(Dim::Lit(5))),
        ],
        vec![scalar("scale")],
        Pattern::CsrAccum {
            slots: SYM("s"),
            width: SYM("w"),
            vocab: SYM("v"),
            dst_buf: 0,
            uniq_buf: 1,
            src_buf: 2,
            off_buf: 3,
            cnt_buf: 4,
            rows_buf: 5,
            scale_param: 0,
        },
    );
    let env = [("s", 2), ("w", 3), ("v", 5)];
    let inputs = [
        real(&[width, vocab], &dst0),
        index(&[slots], &uniq),
        real(&[nr, width], &src),
        index(&[slots], &off),
        index(&[slots], &cnt),
        index(&[5], &rows),
        real(&[], &[scale]),
    ];
    check(
        &k,
        &env,
        &inputs,
        &[dst],
        &[
            "stablehlo.gather",
            "stablehlo.scatter",
            "stablehlo.dot_general",
        ],
    );
}

#[test]
fn lse_parity() {
    let (h, sq, sk, d) = (2usize, 2usize, 4usize, 2usize);
    let q: Vec<f32> = (0..h * sq * d)
        .map(|i| (i % 5) as f32 * 0.3 - 0.6)
        .collect();
    let kk: Vec<f32> = (0..h * sk * d)
        .map(|i| (i % 7) as f32 * 0.2 - 0.5)
        .collect();
    let v: Vec<f32> = (0..h * sk * d).map(|i| (i % 3) as f32 - 0.7).collect();
    let mut out = vec![0.0_f32; h * sq * d];
    let mut lse = vec![0.0_f32; h * sq];
    for a in 0..h {
        for i in 0..sq {
            let limit = i as i64 + sk as i64 - sq as i64;
            let mut sc = vec![f32::MIN; sk];
            for (j, s) in sc.iter_mut().enumerate() {
                if j as i64 <= limit {
                    *s = (0..d)
                        .map(|e| q[(a * sq + i) * d + e] * kk[(a * sk + j) * d + e])
                        .sum::<f32>()
                        / (d as f32).sqrt();
                }
            }
            let top = sc.iter().copied().fold(f32::MIN, f32::max);
            let ex: Vec<f32> = sc.iter().map(|s| (s - top).exp()).collect();
            let tot: f32 = ex.iter().sum();
            lse[a * sq + i] = (top + tot.ln()) * std::f32::consts::LOG2_E;
            for e in 0..d {
                out[(a * sq + i) * d + e] =
                    (0..sk).map(|j| ex[j] / tot * v[(a * sk + j) * d + e]).sum();
            }
        }
    }
    let qs = Shape::BatchedMat(SYM("h"), SYM("sq"), SYM("d"));
    let ks = Shape::BatchedMat(SYM("h"), SYM("sk"), SYM("d"));
    let kern = spec(
        "flash",
        vec![
            buf("q", qs, Access::Read),
            buf("k", ks, Access::Read),
            buf("v", ks, Access::Read),
            buf("o", qs, Access::Write),
            buf("lse", Shape::Mat(SYM("h"), SYM("sq")), Access::Write),
        ],
        vec![],
        Pattern::FlashAttn {
            seq_q: SYM("sq"),
            seq_kv: SYM("sk"),
            heads: SYM("h"),
            head_dim: SYM("d"),
            mask: AttnMask::Causal,
            canvas0: Dim::Lit(0),
            q_buf: 0,
            k_buf: 1,
            v_buf: 2,
            out_buf: 3,
        },
    );
    let env = [
        ("h", h as u32),
        ("sq", sq as u32),
        ("sk", sk as u32),
        ("d", d as u32),
    ];
    let inputs = [
        real(&[h, sq, d], &q),
        real(&[h, sk, d], &kk),
        real(&[h, sk, d], &v),
    ];
    check(
        &kern,
        &env,
        &inputs,
        &[out, lse],
        &["stablehlo.log", "stablehlo.exponential"],
    );
}

#[test]
fn row_csr() {
    let (slots, width, vocab, nr) = (2usize, 3usize, 5usize, 4usize);
    let src: Vec<f32> = (0..nr * width).map(|i| i as f32 * 0.5 - 2.0).collect();
    let rows = [2, 0, 3, 1, 2];
    let (off, cnt, uniq) = ([0, 2], [2, 3], [4, 1]);
    let dst0: Vec<f32> = (0..vocab * width).map(|i| i as f32 * 0.1).collect();
    let scale = 0.5_f32;
    let mut dst = dst0.clone();
    for s in 0..slots {
        for r in 0..width {
            let sum: f32 = (off[s]..off[s] + cnt[s])
                .map(|p| src[rows[p as usize] as usize * width + r])
                .sum();
            dst[uniq[s] as usize * width + r] += scale * sum;
        }
    }
    let k = spec(
        "row_accum",
        vec![
            buf("dst", Shape::Mat(SYM("v"), SYM("w")), Access::ReadWrite),
            ibuf("uniq", Shape::Vec(SYM("s"))),
            buf("src", Shape::Mat(Dim::Lit(4), SYM("w")), Access::Read),
            ibuf("off", Shape::Vec(SYM("s"))),
            ibuf("cnt", Shape::Vec(SYM("s"))),
            ibuf("rows", Shape::Vec(Dim::Lit(5))),
        ],
        vec![scalar("scale")],
        Pattern::CsrAccum {
            slots: SYM("s"),
            width: SYM("w"),
            vocab: SYM("v"),
            dst_buf: 0,
            uniq_buf: 1,
            src_buf: 2,
            off_buf: 3,
            cnt_buf: 4,
            rows_buf: 5,
            scale_param: 0,
        },
    );
    let env = [("s", 2), ("w", 3), ("v", 5)];
    let inputs = [
        real(&[vocab, width], &dst0),
        index(&[slots], &uniq),
        real(&[nr, width], &src),
        index(&[slots], &off),
        index(&[slots], &cnt),
        index(&[5], &rows),
        real(&[], &[scale]),
    ];
    check(
        &k,
        &env,
        &inputs,
        &[dst],
        &["stablehlo.scatter", "stablehlo.dot_general"],
    );
}

#[test]
fn epi_parity() {
    let (bt, m, n, k) = (2usize, 2usize, 3usize, 4usize);
    let a: Vec<f32> = (0..bt * m * k)
        .map(|i| (i % 5) as f32 * 0.4 - 0.8)
        .collect();
    let b: Vec<f32> = (0..bt * k * n)
        .map(|i| (i % 7) as f32 * 0.25 - 0.5)
        .collect();
    let bias: Vec<f32> = vec![0.25, -0.5, 1.0];
    let scale = 0.75_f32;
    let mut expected = vec![0.0_f32; bt * m * n];
    for q in 0..bt {
        for i in 0..m {
            for j in 0..n {
                let mut s = 0.0;
                for l in 0..k {
                    s += a[(q * m + i) * k + l] * b[(q * k + l) * n + j];
                }
                expected[(q * m + i) * n + j] = ((s + bias[j]) * scale).max(0.0);
            }
        }
    }
    let ep = Expr::max(
        Expr::mul(Expr::add(Expr::acc(), Expr::mat(2)), Expr::param(0)),
        Expr::c(0.0),
    );
    let kern = spec(
        "gemm_epilogue",
        vec![
            buf(
                "lhs",
                Shape::BatchedMat(SYM("b"), SYM("m"), SYM("k")),
                Access::Read,
            ),
            buf(
                "rhs",
                Shape::BatchedMat(SYM("b"), SYM("k"), SYM("n")),
                Access::Read,
            ),
            buf("bias", Shape::Vec(SYM("n")), Access::Read),
            buf(
                "out",
                Shape::BatchedMat(SYM("b"), SYM("m"), SYM("n")),
                Access::Write,
            ),
        ],
        vec![scalar("scale")],
        Pattern::Gemm {
            m: SYM("m"),
            n: SYM("n"),
            k: SYM("k"),
            batch: SYM("b"),
            trans_a: false,
            trans_b: false,
            accum: false,
            a_buf: 0,
            b_buf: 1,
            c_buf: 3,
            alpha_param: None,
            epilogue: Some(ep),
        },
    );
    let env = [("b", 2), ("m", 2), ("n", 3), ("k", 4)];
    let inputs = [
        real(&[bt, m, k], &a),
        real(&[bt, k, n], &b),
        real(&[n], &bias),
        real(&[], &[scale]),
    ];
    check(
        &kern,
        &env,
        &inputs,
        &[expected],
        &["stablehlo.broadcast_in_dim", "stablehlo.maximum"],
    );
}

#[test]
fn flash_parity() {
    for (sq, sk, causal) in [(3usize, 3usize, true), (3, 3, false), (2, 4, true)] {
        let (h, d) = (2usize, 2usize);
        let q: Vec<f32> = (0..h * sq * d)
            .map(|i| (i % 5) as f32 * 0.3 - 0.6)
            .collect();
        let kk: Vec<f32> = (0..h * sk * d)
            .map(|i| (i % 7) as f32 * 0.2 - 0.5)
            .collect();
        let v: Vec<f32> = (0..h * sk * d).map(|i| (i % 3) as f32 - 0.7).collect();
        let mut out = vec![0.0_f32; h * sq * d];
        for a in 0..h {
            for i in 0..sq {
                let limit = i as i64 + sk as i64 - sq as i64;
                let mut sc = vec![f32::MIN; sk];
                for (j, s) in sc.iter_mut().enumerate() {
                    if !causal || j as i64 <= limit {
                        *s = (0..d)
                            .map(|e| q[(a * sq + i) * d + e] * kk[(a * sk + j) * d + e])
                            .sum::<f32>()
                            / (d as f32).sqrt();
                    }
                }
                let top = sc.iter().copied().fold(f32::MIN, f32::max);
                let ex: Vec<f32> = sc.iter().map(|s| (s - top).exp()).collect();
                let tot: f32 = ex.iter().sum();
                for e in 0..d {
                    out[(a * sq + i) * d + e] =
                        (0..sk).map(|j| ex[j] / tot * v[(a * sk + j) * d + e]).sum();
                }
            }
        }
        let qs = Shape::BatchedMat(SYM("h"), SYM("sq"), SYM("d"));
        let ks = Shape::BatchedMat(SYM("h"), SYM("sk"), SYM("d"));
        let kern = spec(
            "flash",
            vec![
                buf("q", qs, Access::Read),
                buf("k", ks, Access::Read),
                buf("v", ks, Access::Read),
                buf("o", qs, Access::Write),
            ],
            vec![],
            Pattern::FlashAttn {
                seq_q: SYM("sq"),
                seq_kv: SYM("sk"),
                heads: SYM("h"),
                head_dim: SYM("d"),
                mask: if causal {
                    AttnMask::Causal
                } else {
                    AttnMask::None
                },
                canvas0: Dim::Lit(0),
                q_buf: 0,
                k_buf: 1,
                v_buf: 2,
                out_buf: 3,
            },
        );
        let env = [("h", 2), ("sq", sq as u32), ("sk", sk as u32), ("d", 2)];
        let inputs = [
            real(&[h, sq, d], &q),
            real(&[h, sk, d], &kk),
            real(&[h, sk, d], &v),
        ];
        let mut needles = vec![
            "stablehlo.dot_general",
            "stablehlo.exponential",
            "stablehlo.divide",
            "applies stablehlo.maximum",
            "applies stablehlo.add",
        ];
        if causal {
            needles.extend(["stablehlo.compare LE", "stablehlo.select"]);
        }
        check(&kern, &env, &inputs, &[out], &needles);
    }
}
