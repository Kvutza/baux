use super::{
    AdGraph, AdOps, Axis, BackpropPolicy, CreditKind, CustomSpec, Graph, KaczPolicy, Module,
    NaturalPolicy, PullPolicy, Recipe, Tensor, fn_vjp,
};
use crate::ops;
use crate::plan::PlanOp;
use crate::target::Cpu;
use crate::{BinOp, DType, FpMode, GemmOp, Pattern, ReduceOp, UnOp, metal, tileir};

#[test]
fn test_shapes() -> Result<(), String> {
    let mut g = Graph::default();
    assert!(g.input(u32::MAX, 2).is_err());
    assert!(g.input(1, 0).is_err());
    let a = g.input(7, 4)?;
    let b = g.input(4, 3)?;
    assert!(g.binary(BinOp::Add, a, b).is_err());
    assert!(g.dot(GemmOp::Nt, a, b).is_err());
    let c = g.dot(GemmOp::Nn, a, b)?;
    let sum = g.reduce(ReduceOp::Sum, Axis::Cols, c)?;
    let seed = g.input(7, 1)?;
    assert!(g.vjp(sum, c, &[a, b]).is_err());
    let grad = g.vjp(sum, seed, &[a, b])?;
    assert_eq!(g.shape(grad[0])?, [7, 4]);
    assert_eq!(g.shape(grad[1])?, [4, 3]);
    Ok(())
}

fn normalized() -> Result<Module, String> {
    let mut g = Graph::default();
    let x = g.input(5, 4)?;
    let w = g.input(4, 3)?;
    let bias = g.input(1, 3)?;
    let seed = g.input(5, 3)?;
    let z = g.dot(GemmOp::Nn, x, w)?;
    let z = g.binary(BinOp::Add, z, bias)?;
    let h = g.unary(UnOp::Tanh, z)?;
    let sq = g.binary(BinOp::Mul, h, h)?;
    let ss = g.reduce(ReduceOp::Sum, Axis::Cols, sq)?;
    let eps = g.scalar(0.375)?;
    let ss = g.binary(BinOp::Add, ss, eps)?;
    let norm = g.unary(UnOp::Rsqrt, ss)?;
    let y = g.binary(BinOp::Mul, h, norm)?;
    let mut outputs = vec![y];
    outputs.extend(g.vjp(y, seed, &[x, w, bias])?);
    g.lower(&outputs, Default::default())
}

fn reference(args: &[Vec<f64>]) -> Vec<f64> {
    let mut result = vec![];
    for i in 0..5 {
        let mut row = [0.; 3];
        for (j, y) in row.iter_mut().enumerate() {
            let z = (0..4)
                .map(|k| args[0][i * 4 + k] * args[1][k * 3 + j])
                .sum::<f64>();
            *y = (z + args[2][j]).tanh();
        }
        let den = (0.375 + row.iter().map(|x| x * x).sum::<f64>()).sqrt();
        result.extend(row.map(|x| x / den));
    }
    result
}

fn objective(args: &[Vec<f64>]) -> f64 {
    reference(args)
        .iter()
        .zip(&args[3])
        .map(|(a, b)| a * b)
        .sum()
}

fn check_grads(inputs: &[Vec<f32>], results: &[Vec<f32>]) {
    let mut args: Vec<Vec<_>> = inputs
        .iter()
        .map(|a| a.iter().copied().map(f64::from).collect())
        .collect();
    let mut expected = vec![reference(&args)];
    let h = 1e-5;
    for i in 0..3 {
        let mut row = Vec::new();
        for j in 0..args[i].len() {
            let orig = args[i][j];
            args[i][j] = orig + h;
            let high = objective(&args);
            args[i][j] = orig - h;
            let low = objective(&args);
            args[i][j] = orig;
            row.push((high - low) / (2. * h));
        }
        expected.push(row);
    }
    assert_eq!(results.len(), expected.len());
    for (i, (got, want)) in results.iter().zip(expected).enumerate() {
        assert_eq!(got.len(), want.len());
        for (j, (&a, b)) in got.iter().zip(want).enumerate() {
            assert!(
                (f64::from(a) - b).abs() < 2e-5,
                "output {i}[{j}] got {a}, wanted {b}"
            );
        }
    }
}

#[test]
fn test_pullbacks() -> Result<(), String> {
    let m = normalized()?;
    let inputs: Vec<Vec<_>> = [20, 12, 3, 15]
        .into_iter()
        .map(|n| {
            (0..n)
                .map(|i| ((i * 7 + n) % 23) as f32 / 13. - 0.9)
                .collect()
        })
        .collect();
    for recipe in [Recipe::Separate, Recipe::Fuse, Recipe::Sink] {
        let ex = m.graph.clone().compile(recipe)?;
        println!(
            "{recipe:?} {} launches, {} bytes",
            ex.plan.steps.len(),
            ex.plan.scratch_bytes()
        );
        check_grads(&inputs, &m.run(Cpu, recipe, &inputs)?);
        for (spec, _) in &ex.specs {
            spec.validate()?;
            metal::emit_metal(spec)?;
            let bytes = tileir::emit_bytecode(spec, 100, tileir::TileIrVersion::V13_3)?;
            tileir::decode_header(&bytes)?;
        }
    }
    Ok(())
}

#[test]
fn test_chain() -> Result<(), String> {
    let mut g = Graph::default();
    let a = g.input(24, 3)?;
    let b = g.input(3, 64)?;
    let c = g.input(64, 2)?;
    let ab = g.dot(GemmOp::Nn, a, b)?;
    let abc = g.dot(GemmOp::Nn, ab, c)?;
    let out = g.unary(UnOp::Tanh, abc)?;
    assert!(
        g.reassociate(&[out], FpMode::Strict, 8)?
            .certificates
            .is_empty()
    );
    assert!(
        g.reassociate(&[out, ab], FpMode::Relaxed, 8)?
            .certificates
            .is_empty()
    );
    let result = g.reassociate(&[out], FpMode::Relaxed, 8)?;
    let [proof] = &result.certificates[..] else {
        panic!("one changed matrix chain expected")
    };
    assert_eq!((proof.before, proof.after), (7680, 528));
    println!("{}", result.lean());
    let before = g.lower(&[out], Default::default())?;
    let after = result.graph.lower(&result.outputs, Default::default())?;
    let inputs: Vec<Vec<_>> = [72, 192, 128]
        .into_iter()
        .map(|n| (0..n).map(|i| (i % 7) as f32 / 6. - 0.5).collect())
        .collect();
    let x = before.run(Cpu, Recipe::Separate, &inputs)?;
    let y = after.run(Cpu, Recipe::Sink, &inputs)?;
    assert_eq!(x[0].len(), 48);
    assert!(x[0].iter().zip(&y[0]).all(|(l, r)| (l - r).abs() < 2e-5));
    Ok(())
}

#[test]
fn test_operands() -> Result<(), String> {
    let mut g = Graph::default();
    let a = g.input(4, 1)?;
    let b = g.input(1, 4)?;
    let p = g.input(4, 1)?;
    let sq = g.binary(BinOp::Add, a, b)?; // [4, 4] square broadcast
    let dup = g.binary(BinOp::Mul, sq, sq)?; // repeated operand
    let two = g.scalar(2.0)?;
    let shifted = g.binary(BinOp::Add, dup, two)?;
    let out = g.select(p, shifted, b)?; // predicate [4,1], a [4,4], b [1,4]
    let m = g.lower(&[out], Default::default())?;
    let inputs = vec![
        vec![1.0, -2.0, 3.0, 0.5],
        vec![0.5, 1.5, -1.0, 2.0],
        vec![1.0, -1.0, 1.0, 0.0],
    ];
    for recipe in [Recipe::Separate, Recipe::Fuse, Recipe::Sink] {
        let got = m.run(Cpu, recipe, &inputs)?;
        assert_eq!(got[0].len(), 16);
        for r in 0..4 {
            for c in 0..4 {
                let s = inputs[0][r] + inputs[1][c];
                let want = if inputs[2][r] > 0.0 {
                    s * s + 2.0
                } else {
                    inputs[1][c]
                };
                assert!(
                    (got[0][r * 4 + c] - want).abs() < 1e-5,
                    "recipe {recipe:?} ({r},{c}): got {} want {want}",
                    got[0][r * 4 + c]
                );
            }
        }
    }
    Ok(())
}

#[test]
fn test_gradops() -> Result<(), String> {
    // 1. All 4 GemmOp transpose layouts (Nn, Nt, Tn, Tt) checked by finite
    //    differences.
    for op in [GemmOp::Nn, GemmOp::Nt, GemmOp::Tn, GemmOp::Tt] {
        let (ta, tb) = op.trans();
        let (m, k, n) = (3u32, 4u32, 2u32);
        let a_sh = if ta { [k, m] } else { [m, k] };
        let b_sh = if tb { [n, k] } else { [k, n] };
        let mut g = Graph::default();
        let a = g.input(a_sh[0], a_sh[1])?;
        let b = g.input(b_sh[0], b_sh[1])?;
        let s = g.input(m, n)?;
        let y = g.dot(op, a, b)?;
        let grads = g.vjp(y, s, &[a, b])?;
        let mut outs = vec![y];
        outs.extend(grads);
        let module = g.lower(&outs, Default::default())?;
        let base_in: Vec<Vec<f32>> = [a_sh[0] * a_sh[1], b_sh[0] * b_sh[1], m * n]
            .into_iter()
            .enumerate()
            .map(|(idx, len)| {
                (0..len)
                    .map(|i| ((i * 5 + idx as u32 * 3 + 1) % 11) as f32 * 0.17 - 0.8)
                    .collect()
            })
            .collect();
        let res = module.run(Cpu, Recipe::Sink, &base_in)?;
        let eps = 1e-3f32;
        for wrt_idx in 0..2 {
            for elem in 0..base_in[wrt_idx].len() {
                let mut plus = base_in.clone();
                let mut minus = base_in.clone();
                plus[wrt_idx][elem] += eps;
                minus[wrt_idx][elem] -= eps;
                let yp = &module.run(Cpu, Recipe::Separate, &plus)?[0];
                let ym = &module.run(Cpu, Recipe::Separate, &minus)?[0];
                let fd: f32 = yp
                    .iter()
                    .zip(ym)
                    .zip(&base_in[2])
                    .map(|((&p, &q), &w)| w * (p - q) / (2.0 * eps))
                    .sum();
                let ana = res[1 + wrt_idx][elem];
                assert!(
                    (ana - fd).abs() < 2e-3,
                    "{op:?} wrt={wrt_idx} elem={elem}: ana={ana} fd={fd}"
                );
            }
        }
    }

    // 2. Div, Sqrt, Rsqrt, Abs, and Max/Min tie splitting.
    let mut g = Graph::default();
    let x = g.input(2, 3)?;
    let y = g.input(2, 3)?;
    let seed = g.input(2, 3)?;
    let s1 = g.unary(UnOp::Sqrt, x)?;
    let s2 = g.unary(UnOp::Rsqrt, y)?;
    let q = g.binary(BinOp::Div, s1, s2)?;
    let mx = g.binary(BinOp::Max, q, x)?;
    let out = g.unary(UnOp::Abs, mx)?;
    let grads = g.vjp(out, seed, &[x, y])?;
    let m = g.lower(&[out, grads[0], grads[1]], Default::default())?;
    let inputs = vec![
        vec![1.5, 2.0, 2.5, 3.0, 1.2, 4.0],
        vec![1.1, 2.2, 0.9, 1.7, 2.5, 1.3],
        vec![0.4, -0.7, 1.2, -0.3, 0.8, 0.5],
    ];
    let res = m.run(Cpu, Recipe::Sink, &inputs)?;
    let eps = 1e-3f32;
    for wrt_idx in 0..2 {
        for elem in 0..6 {
            let mut plus = inputs.clone();
            let mut minus = inputs.clone();
            plus[wrt_idx][elem] += eps;
            minus[wrt_idx][elem] -= eps;
            let yp = &m.run(Cpu, Recipe::Separate, &plus)?[0];
            let ym = &m.run(Cpu, Recipe::Separate, &minus)?[0];
            let fd: f32 = yp
                .iter()
                .zip(ym)
                .zip(&inputs[2])
                .map(|((&p, &q), &w)| w * (p - q) / (2.0 * eps))
                .sum();
            let ana = res[1 + wrt_idx][elem];
            assert!(
                (ana - fd).abs() < 5e-3,
                "elemwise wrt={wrt_idx} elem={elem}: ana={ana} fd={fd}"
            );
        }
    }

    // 3. Exact tie-splitting for BinOp::Max and ReduceOp::Max.
    let mut gt = Graph::default();
    let a = gt.input(1, 3)?;
    let b = gt.input(1, 3)?;
    let s = gt.input(1, 3)?;
    let mxy = gt.binary(BinOp::Max, a, b)?;
    let gtie = gt.vjp(mxy, s, &[a, b])?;
    let mt = gt.lower(&[gtie[0], gtie[1]], Default::default())?;
    let tie_res = mt.run(
        Cpu,
        Recipe::Separate,
        &[
            vec![2.0, 2.0, 1.0],
            vec![2.0, 1.0, 3.0],
            vec![4.0, 6.0, 8.0],
        ],
    )?;
    assert_eq!(tie_res[0], vec![2.0, 6.0, 0.0]);
    assert_eq!(tie_res[1], vec![2.0, 0.0, 8.0]);

    let mut gr = Graph::default();
    let r = gr.input(1, 4)?;
    let sr = gr.input(1, 1)?;
    let rmx = gr.reduce(ReduceOp::Max, Axis::Cols, r)?;
    let gr_out = gr.vjp(rmx, sr, &[r])?;
    let mr = gr.lower(&[gr_out[0]], Default::default())?;
    let red_tie = mr.run(
        Cpu,
        Recipe::Separate,
        &[vec![5.0, 1.0, 5.0, 3.0], vec![6.0]],
    )?;
    assert_eq!(red_tie[0], vec![3.0, 0.0, 3.0, 0.0]);
    Ok(())
}

fn rms_custom(
    g: &mut Graph,
    x: Tensor,
    w: Tensor,
    rows: u32,
    cols: u32,
    eps: f32,
) -> Result<(Tensor, Tensor), String> {
    let inv_n = 1.0f32 / (cols as f32);
    let rule = fn_vjp("rms_vjp", move |g, _policy, saved, out_cts| {
        let (x, w, ss, _y) = (saved[0], saved[1], saved[2], saved[3]);
        let Some(dy) = out_cts[1] else {
            return Ok(vec![None, None]);
        };
        let eps_s = g.scalar(eps)?;
        let inv_s = g.scalar(inv_n)?;
        let mean_sq = g.binary(BinOp::Mul, ss, inv_s)?;
        let var = g.binary(BinOp::Add, mean_sq, eps_s)?;
        let inv_rms = g.unary(UnOp::Rsqrt, var)?;
        let x_hat = g.binary(BinOp::Mul, x, inv_rms)?;
        let dw_full = g.binary(BinOp::Mul, dy, x_hat)?;
        let dw = g.reduce(ReduceOp::Sum, Axis::Rows, dw_full)?;
        let dy_w = g.binary(BinOp::Mul, dy, w)?;
        let dot_terms = g.binary(BinOp::Mul, dy_w, x)?;
        let dot = g.reduce(ReduceOp::Sum, Axis::Cols, dot_terms)?;
        let inv_rms3 = g.binary(BinOp::Div, inv_rms, var)?;
        let coeff = g.binary(BinOp::Mul, dot, inv_s)?;
        let coeff = g.binary(BinOp::Mul, coeff, inv_rms3)?;
        let term1 = g.binary(BinOp::Mul, dy_w, inv_rms)?;
        let term2 = g.binary(BinOp::Mul, x, coeff)?;
        let dx = g.binary(BinOp::Sub, term1, term2)?;
        Ok(vec![Some(dx), Some(dw)])
    });
    let outs = g.custom(CustomSpec {
        name: "rms_norm",
        inputs: vec![x, w],
        out_shapes: vec![[rows, 1], [rows, cols]],
        out_dtypes: vec![DType::F32, DType::F32],
        spec: ops::rms_norm(),
        dims: vec![("m", rows), ("n", cols)],
        scalars: vec![inv_n, eps],
        saved: vec![],
        rule,
    })?;
    Ok((outs[0], outs[1]))
}

#[test]
fn test_customvjp() -> Result<(), String> {
    let (m, d, eps) = (4u32, 3u32, 1.0e-4f32);
    let mut g = Graph::default();
    let x = g.input(m, d)?;
    let w_n = g.input(1, d)?;
    let w_lin = g.input(d, d)?;
    let seed = g.input(m, d)?;
    let (_ss, x_n) = rms_custom(&mut g, x, w_n, m, d, eps)?;
    let proj = g.dot(GemmOp::Nn, x_n, w_lin)?;
    let out = g.binary(BinOp::Add, x, proj)?; // residual skip
    let grads = g.vjp(out, seed, &[x, w_n, w_lin])?;
    let module = g.lower(&[out, grads[0], grads[1], grads[2]], Default::default())?;

    let inputs = vec![
        vec![
            0.4, -0.7, 1.1, -0.3, 0.9, 0.2, 1.3, -0.5, 0.6, -0.8, 0.1, 0.7,
        ],
        vec![1.2, 0.8, 1.5],
        vec![0.5, -0.4, 0.3, 0.2, 0.7, -0.6, -0.1, 0.4, 0.8],
        vec![
            0.3, -0.5, 0.7, 0.2, 0.4, -0.6, 0.8, -0.1, 0.5, -0.2, 0.6, -0.3,
        ],
    ];

    let ref_obj = |args: &[Vec<f64>]| -> f64 {
        let mut tot = 0.0;
        let inv_d = 1.0 / f64::from(d);
        for r in 0..m as usize {
            let mut ss = 0.0;
            for c in 0..d as usize {
                let v = args[0][r * d as usize + c];
                ss += v * v;
            }
            let inv_rms = 1.0 / (ss * inv_d + f64::from(eps)).sqrt();
            let mut xn = [0.0; 3];
            for c in 0..d as usize {
                xn[c] = args[0][r * d as usize + c] * inv_rms * args[1][c];
            }
            for j in 0..d as usize {
                let mut p = args[0][r * d as usize + j];
                for k in 0..d as usize {
                    p += xn[k] * args[2][k * d as usize + j];
                }
                tot += p * args[3][r * d as usize + j];
            }
        }
        tot
    };

    for recipe in [Recipe::Separate, Recipe::Fuse, Recipe::Sink] {
        let res = module.run(Cpu, recipe, &inputs)?;
        let ex = module.graph.clone().compile(recipe)?;
        for (spec, _) in &ex.specs {
            spec.validate()?;
            metal::emit_metal(spec)?;
            let bytes = tileir::emit_bytecode(spec, 100, tileir::TileIrVersion::V13_3)?;
            tileir::decode_header(&bytes)?;
        }
        let mut args: Vec<Vec<f64>> = inputs
            .iter()
            .map(|v| v.iter().map(|&x| f64::from(x)).collect())
            .collect();
        let h = 1.0e-5;
        for wi in 0..3 {
            for j in 0..args[wi].len() {
                let orig = args[wi][j];
                args[wi][j] = orig + h;
                let hi = ref_obj(&args);
                args[wi][j] = orig - h;
                let lo = ref_obj(&args);
                args[wi][j] = orig;
                let fd = (hi - lo) / (2.0 * h);
                let got = f64::from(res[1 + wi][j]);
                assert!(
                    (got - fd).abs() < 2.0e-4,
                    "{recipe:?} wrt={wi}[{j}]: got={got} fd={fd}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn test_policies() -> Result<(), String> {
    // Build ONE shared forward graph: y = tanh(x @ w1) @ w2.
    let mut g = Graph::default();
    let x = g.input(4, 3)?;
    let w1 = g.input(3, 5)?;
    let w2 = g.input(5, 2)?;
    let v1 = g.input(5, 3)?; // Kacz dual for w1
    let v2 = g.input(2, 5)?; // Kacz dual for w2
    let seed = g.input(4, 2)?;
    let h1 = g.dot(GemmOp::Nn, x, w1)?;
    let act = g.unary(UnOp::Tanh, h1)?;
    let y = g.dot(GemmOp::Nn, act, w2)?;

    // 1. Backprop policy: exact W^T gradients.
    let mut g_bp = g.clone();
    let bp_grads = g_bp.vjp_with(y, seed, &[x, w1, w2], &BackpropPolicy)?;
    let m_bp = g_bp.lower(
        &[y, bp_grads[0], bp_grads[1], bp_grads[2]],
        Default::default(),
    )?;

    // 2. Kacz policy: 0-W^T dual transport.
    let mut g_kz = g.clone();
    let kacz = KaczPolicy::new().bind_dual(w1, v1).bind_dual(w2, v2);
    assert_eq!(kacz.kind(), CreditKind::Kacz);
    let kz_grads = g_kz.vjp_with(y, seed, &[x, w1, w2], &kacz)?;
    let m_kz = g_kz.lower(
        &[y, kz_grads[0], kz_grads[1], kz_grads[2]],
        Default::default(),
    )?;

    // Verify structurally that Kacz emits ZERO W^T GEMMs (`trans_b == true`).
    let ex_kz = m_kz.graph.clone().compile(Recipe::Separate)?;
    for step in &ex_kz.plan.steps {
        if let PlanOp::Kernel { spec_idx, .. } = &step.op {
            let (spec, _) = &ex_kz.specs[*spec_idx];
            if let Pattern::Gemm { trans_b, .. } = spec.pattern {
                assert!(
                    !trans_b,
                    "KaczPolicy leaked a trans_b (W^T) GEMM: {:?}",
                    spec
                );
            }
        }
    }

    // Fail-fast: unbound weight under KaczPolicy must return Err.
    let mut g_bad_kz = g.clone();
    let incomplete_kz = KaczPolicy::new().bind_dual(w1, v1);
    assert!(
        g_bad_kz
            .vjp_with(y, seed, &[x, w1, w2], &incomplete_kz)
            .is_err()
    );

    // Numerical check: when v1 == w1^T and v2 == w2^T, Kacz matches Backprop
    // bit-closely!
    let xv: Vec<f32> = (0..12).map(|i| (i as f32) * 0.13 - 0.6).collect();
    let w1v: Vec<f32> = (0..15).map(|i| ((i * 3) % 11) as f32 * 0.1 - 0.4).collect();
    let w2v: Vec<f32> = (0..10)
        .map(|i| ((i * 7) % 13) as f32 * 0.08 - 0.5)
        .collect();
    let mut w1t = vec![0.0f32; 15];
    for r in 0..3 {
        for c in 0..5 {
            w1t[c * 3 + r] = w1v[r * 5 + c];
        }
    }
    let mut w2t = vec![0.0f32; 10];
    for r in 0..5 {
        for c in 0..2 {
            w2t[c * 5 + r] = w2v[r * 2 + c];
        }
    }
    let sv: Vec<f32> = (0..8).map(|i| (i as f32) * 0.15 - 0.3).collect();
    let inputs = vec![xv, w1v, w2v, w1t, w2t, sv];
    let r_bp = m_bp.run(Cpu, Recipe::Fuse, &inputs)?;
    let r_kz = m_kz.run(Cpu, Recipe::Fuse, &inputs)?;
    for k in 0..4 {
        for (a, b) in r_bp[k].iter().zip(&r_kz[k]) {
            assert!((a - b).abs() < 1.0e-5, "out[{k}] mismatch: bp={a} kz={b}");
        }
    }

    // 3. NaturalPolicy: strict 0-W^T + 0-deriv (rejects unmapped Dot / Tanh,
    //    accepts forward-only rules).
    let mut g_nat_fail = g.clone();
    assert!(
        g_nat_fail
            .vjp_with(y, seed, &[x, w1, w2], &NaturalPolicy::new())
            .is_err()
    );
    let mut g_nat = g.clone();
    let dot_nat = |dual: Tensor| {
        fn_vjp("nat_dot", move |g, _p, saved, out_cts| {
            let (a, _b, _y) = (saved[0], saved[1], saved[2]);
            let Some(dy) = out_cts[0] else {
                return Ok(vec![None, None]);
            };
            let da = g.dot(GemmOp::Nn, dy, dual)?;
            let db = g.dot(GemmOp::Tn, a, dy)?;
            Ok(vec![Some(da), Some(db)])
        })
    };
    let tanh_nat = fn_vjp("nat_tanh", |g, _p, saved, out_cts| {
        let (_x, y) = (saved[0], saved[1]);
        let Some(dy) = out_cts[0] else {
            return Ok(vec![None]);
        };
        // Forward-only scalar slope proxy `0.5 * dy + 0.0 * y` (zero analytical deriv
        // op).
        let half = g.scalar(0.5)?;
        let z = g.scalar(0.0)?;
        let zy = g.binary(BinOp::Mul, y, z)?;
        let scaled = g.binary(BinOp::Mul, dy, half)?;
        Ok(vec![Some(g.binary(BinOp::Add, scaled, zy)?)])
    });
    let nat = NaturalPolicy::new()
        .bind_dot(h1, dot_nat(v1))
        .bind_dot(y, dot_nat(v2))
        .bind_unary(act, tanh_nat);
    assert_eq!(nat.kind(), CreditKind::Natural);
    let nat_grads = g_nat.vjp_with(y, seed, &[x, w1, w2], &nat)?;
    let m_nat = g_nat.lower(
        &[y, nat_grads[0], nat_grads[1], nat_grads[2]],
        Default::default(),
    )?;
    let r_nat = m_nat.run(Cpu, Recipe::Fuse, &inputs)?;
    assert!(r_nat.iter().flatten().all(|v| v.is_finite()));
    Ok(())
}

#[test]
fn test_remat() -> Result<(), String> {
    let (m, d, depth) = (8u32, 8u32, 6usize);
    let build_graph = |use_remat: bool| -> Result<(Module, Vec<Vec<f32>>), String> {
        let mut g = Graph::default();
        let x0 = g.input(m, d)?;
        let mut ws = Vec::with_capacity(depth);
        for _ in 0..depth {
            ws.push(g.input(d, d)?);
        }
        let seed = g.input(m, d)?;
        let mut cur = x0;
        for &w in &ws {
            if use_remat {
                let outs = g.remat(&[cur, w], |sub, ins| {
                    let h = sub.dot(GemmOp::Nn, ins[0], ins[1])?;
                    let a = sub.unary(UnOp::Tanh, h)?;
                    let sq = sub.binary(BinOp::Mul, a, a)?;
                    let y = sub.binary(BinOp::Add, a, sq)?;
                    let nxt = sub.binary(BinOp::Add, ins[0], y)?;
                    Ok(vec![nxt])
                })?;
                cur = outs[0];
            } else {
                let h = g.dot(GemmOp::Nn, cur, w)?;
                let a = g.unary(UnOp::Tanh, h)?;
                let sq = g.binary(BinOp::Mul, a, a)?;
                let y = g.binary(BinOp::Add, a, sq)?;
                cur = g.binary(BinOp::Add, cur, y)?;
            }
        }
        let mut wrt = vec![x0];
        wrt.extend_from_slice(&ws);
        let grads = g.vjp(cur, seed, &wrt)?;
        let mut outs = vec![cur];
        outs.extend(grads);
        let module = g.lower(&outs, Default::default())?;
        let mut inputs = Vec::with_capacity(depth + 2);
        inputs.push(
            (0..(m * d))
                .map(|i| ((i * 5) % 13) as f32 * 0.05 - 0.3)
                .collect(),
        );
        for l in 0..depth {
            inputs.push(
                (0..(d * d))
                    .map(|i| ((i * 7 + l as u32 * 3) % 17) as f32 * 0.03 - 0.25)
                    .collect(),
            );
        }
        inputs.push(
            (0..(m * d))
                .map(|i| ((i * 3) % 11) as f32 * 0.04 - 0.2)
                .collect(),
        );
        Ok((module, inputs))
    };

    let (m_full, inputs) = build_graph(false)?;
    let (m_remat, _) = build_graph(true)?;
    let ex_full = m_full.graph.clone().compile(Recipe::Separate)?;
    let ex_remat = m_remat.graph.clone().compile(Recipe::Separate)?;
    assert!(
        ex_remat.plan.scratch_bytes() < ex_full.plan.scratch_bytes(),
        "expected remat to reduce peak scratch bytes: remat={} full={}",
        ex_remat.plan.scratch_bytes(),
        ex_full.plan.scratch_bytes()
    );
    let r_full = m_full.run(Cpu, Recipe::Fuse, &inputs)?;
    let r_remat = m_remat.run(Cpu, Recipe::Fuse, &inputs)?;
    assert_eq!(r_full.len(), r_remat.len());
    for (k, (a, b)) in r_full.iter().zip(&r_remat).enumerate() {
        for (i, (&u, &v)) in a.iter().zip(b).enumerate() {
            assert!(
                (u - v).abs() < 1.0e-4,
                "remat parity mismatch out[{k}][{i}]: full={u} remat={v}"
            );
        }
    }
    Ok(())
}

#[test]
fn test_mixedcast() -> Result<(), String> {
    let mut g = Graph::default();
    let x = g.input(4, 3)?;
    let w = g.input(3, 2)?;
    let seed = g.input(4, 2)?;
    let x_bf = g.cast(x, DType::Bf16)?;
    let w_bf = g.cast(w, DType::Bf16)?;
    let d_bf = g.dot(GemmOp::Nn, x_bf, w_bf)?;
    let y_f16 = g.unary(UnOp::ToF16, d_bf)?;
    let y = g.cast(y_f16, DType::F32)?;
    let grads = g.vjp(y, seed, &[x, w])?;
    let module = g.lower(&[y, grads[0], grads[1]], Default::default())?;
    let inputs = vec![
        vec![
            0.5, -0.25, 0.75, 1.0, -0.5, 0.25, -0.75, 0.5, 0.25, 0.5, -1.0, 0.75,
        ],
        vec![0.5, -0.5, 0.25, 0.75, -0.25, 0.5],
        vec![1.0, -0.5, 0.5, 0.25, -0.75, 0.5, 0.25, -1.0],
    ];
    let out = module.run(Cpu, Recipe::Separate, &inputs)?;
    assert!(out.iter().flatten().all(|v| v.is_finite()));
    // Exact powers-of-two inputs: BF16/FP16 casts are exact, so straight-through
    // matches f64 exactly!
    let mut g_f32 = Graph::default();
    let xf = g_f32.input(4, 3)?;
    let wf = g_f32.input(3, 2)?;
    let sf = g_f32.input(4, 2)?;
    let yf = g_f32.dot(GemmOp::Nn, xf, wf)?;
    let gf = g_f32.vjp(yf, sf, &[xf, wf])?;
    let mf = g_f32.lower(&[yf, gf[0], gf[1]], Default::default())?;
    let want = mf.run(Cpu, Recipe::Separate, &inputs)?;
    for k in 0..3 {
        for (a, b) in out[k].iter().zip(&want[k]) {
            assert!(
                (a - b).abs() < 1.0e-3,
                "mixedcast out[{k}]: got={a} want={b}"
            );
        }
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct ScalarOps;

impl AdOps<Vec<f64>> for ScalarOps {
    type Val = usize;

    fn add(
        &self,
        mut ctx: Vec<f64>,
        a: usize,
        b: usize,
        _shape: [u32; 2],
        _dtype: DType,
    ) -> Result<(Vec<f64>, usize), String> {
        let id = ctx.len();
        ctx.push(ctx[a] + ctx[b]);
        Ok((ctx, id))
    }

    fn add_tri(
        &self,
        mut ctx: Vec<f64>,
        a: usize,
        b: usize,
        c: usize,
        _shape: [u32; 2],
        _dtype: DType,
    ) -> Result<(Vec<f64>, usize), String> {
        let id = ctx.len();
        ctx.push(ctx[a] + ctx[b] + ctx[c]);
        Ok((ctx, id))
    }

    fn cast(
        &self,
        ctx: Vec<f64>,
        a: usize,
        _shape: [u32; 2],
        _from: DType,
        _to: DType,
    ) -> Result<(Vec<f64>, usize), String> {
        Ok((ctx, a))
    }
}

#[test]
fn test_adgraph() -> Result<(), String> {
    // 3-way fan-out + residual + dead auxiliary branch (symbolic zero).
    let mut ctx = vec![2.0f64, 3.0f64, 1.0f64]; // x=2, w=3, seed=1
    let mut ad: AdGraph<Vec<f64>, usize, usize> = AdGraph::new();
    let x = ad.input(0, [1, 1], DType::F32);
    let w = ad.input(1, [1, 1], DType::F32);
    // Unused side branch: pullback must NEVER be called (symbolic zero!).
    let dead_out = ctx.len();
    ctx.push(99.0);
    let _dead = ad.custom_one(
        "dead_branch",
        vec![x],
        (dead_out, [1, 1], DType::F32),
        Box::new(|_c, _p, _cts| Err("dead symbolic-zero pullback was called".into())),
    );
    // y1 = x * w, y2 = x * x, y3 = x + y1 + y2 -> f(x, w) = x + x*w + x^2, df/dx =
    // 1 + w + 2x = 8, df/dw = x = 2.
    let y1_v = ctx.len();
    ctx.push(ctx[0] * ctx[1]);
    let y1 = ad.custom_one(
        "mul_xw",
        vec![x, w],
        (y1_v, [1, 1], DType::F32),
        Box::new(|mut c, pulls, cts| {
            *pulls += 1;
            let dy = cts[0].unwrap();
            let dx = c.len();
            c.push(c[dy] * c[1]);
            let dw = c.len();
            c.push(c[dy] * c[0]);
            Ok((c, vec![Some(dx), Some(dw)]))
        }),
    );
    let y2_v = ctx.len();
    ctx.push(ctx[0] * ctx[0]);
    let y2 = ad.custom_one(
        "sq_x",
        vec![x],
        (y2_v, [1, 1], DType::F32),
        Box::new(|mut c, pulls, cts| {
            *pulls += 1;
            let dy = cts[0].unwrap();
            let dx = c.len();
            c.push(2.0 * c[0] * c[dy]);
            Ok((c, vec![Some(dx)]))
        }),
    );
    let (ctx, s1) = ad.add(ctx, &ScalarOps, x, y1)?;
    let (ctx, out) = ad.add(ctx, &ScalarOps, s1, y2)?;
    let mut pulls = 0usize;
    let (ctx, grads) = ad.vjp(ctx, &ScalarOps, &mut pulls, &[(out, 2)], &[x, w])?;
    assert_eq!(pulls, 2);
    assert!((ctx[grads[0].unwrap()] - 8.0).abs() < 1.0e-12);
    assert!((ctx[grads[1].unwrap()] - 2.0).abs() < 1.0e-12);

    // Severe mutation test: arity mismatch in custom pullback fails fast.
    let mut bad_ad: AdGraph<Vec<f64>, usize, usize> = AdGraph::new();
    let bx = bad_ad.input(0, [1, 1], DType::F32);
    let by = bad_ad.custom_one(
        "bad_arity",
        vec![bx],
        (0, [1, 1], DType::F32),
        Box::new(|c, _p, _cts| Ok((c, vec![]))),
    );
    assert!(
        bad_ad
            .vjp(vec![1.0], &ScalarOps, &mut 0, &[(by, 0)], &[bx])
            .is_err()
    );
    Ok(())
}

#[test]
fn test_mutations() -> Result<(), String> {
    // Mutant 1: a custom pullback that accidentally emits W^T (`trans_b=true`)
    // under `KaczPolicy` must be caught by structural plan inspection.
    let mut g_mut = Graph::default();
    let x = g_mut.input(4, 3)?;
    let w = g_mut.input(3, 2)?;
    let s = g_mut.input(4, 2)?;
    let y = g_mut.dot(GemmOp::Nn, x, w)?;
    let leaky_rule = fn_vjp("leaky_wt", |g, _p, saved, out_cts| {
        let (a, b, _y) = (saved[0], saved[1], saved[2]);
        let dy = out_cts[0].unwrap();
        // Deliberate defect: emits `dy @ w^T` (`GemmOp::Nt`) under Kacz!
        let dx = g.dot(GemmOp::Nt, dy, b)?;
        let dw = g.dot(GemmOp::Tn, a, dy)?;
        Ok(vec![Some(dx), Some(dw)])
    });
    let mut_kz = KaczPolicy::new().bind_rule(y, leaky_rule);
    let grads = g_mut.vjp_with(y, s, &[x, w], &mut_kz)?;
    let m_mut = g_mut.lower(&[grads[0], grads[1]], Default::default())?;
    let ex_mut = m_mut.graph.clone().compile(Recipe::Separate)?;
    let wt_count = ex_mut
        .plan
        .steps
        .iter()
        .filter(|step| {
            if let PlanOp::Kernel { spec_idx, .. } = &step.op {
                matches!(
                    ex_mut.specs[*spec_idx].0.pattern,
                    Pattern::Gemm { trans_b: true, .. }
                )
            } else {
                false
            }
        })
        .count();
    assert!(
        wt_count > 0,
        "mutation check failed: structural scanner did not detect injected W^T GEMM"
    );

    // Mutant 2: dropping a shared residual accumulation edge is caught by FD.
    let mut ctx = vec![2.0f64, 3.0f64, 1.0f64];
    let mut ad_bad: AdGraph<Vec<f64>, usize, ()> = AdGraph::new();
    let bx = ad_bad.input(0, [1, 1], DType::F32);
    let bw = ad_bad.input(1, [1, 1], DType::F32);
    let prod_v = ctx.len();
    ctx.push(ctx[0] * ctx[1]);
    let prod = ad_bad.custom_one(
        "mul",
        vec![bx, bw],
        (prod_v, [1, 1], DType::F32),
        Box::new(|mut c, _, cts| {
            let dy = cts[0].unwrap();
            let dx = c.len();
            c.push(c[dy] * c[1]);
            let dw = c.len();
            c.push(c[dy] * c[0]);
            Ok((c, vec![Some(dx), Some(dw)]))
        }),
    );
    // Deliberate defect: residual `x + x*w` drops cotangent to `x` (`None`).
    let sum_v = ctx.len();
    ctx.push(ctx[0] + ctx[prod_v]);
    let bad_res = ad_bad.custom_one(
        "dropped_res",
        vec![bx, prod],
        (sum_v, [1, 1], DType::F32),
        Box::new(|c, _, cts| Ok((c, vec![None, cts[0]]))),
    );
    let (ctx, bg) = ad_bad.vjp(ctx, &ScalarOps, &mut (), &[(bad_res, 2)], &[bx])?;
    let exact_dx = 1.0 + 3.0; // d/dx (x + x*w) = 1 + w = 4.0
    assert!(
        (ctx[bg[0].unwrap()] - exact_dx).abs() > 0.5,
        "mutation check failed: dropped residual edge was not detected"
    );

    // Mutant 3: broken unbroadcast shape in custom pullback fails fast.
    let mut g_sh = Graph::default();
    let sx = g_sh.input(4, 3)?;
    let ss = g_sh.input(4, 3)?;
    let bad_shape = fn_vjp("bad_shape", |g, _p, _saved, _cts| {
        // Deliberate defect: returns [2, 5] cotangent for [4, 3] input!
        let wrong = g.fill([2, 5], 1.0)?;
        Ok(vec![Some(wrong)])
    });
    let outs = g_sh.custom(CustomSpec {
        name: "id_bad",
        inputs: vec![sx],
        out_shapes: vec![[4, 3]],
        out_dtypes: vec![DType::F32],
        spec: ops::axpby(),
        dims: vec![("m", 4), ("n", 3)],
        scalars: vec![1.0, 0.0, 0.0],
        saved: vec![],
        rule: bad_shape,
    })?;
    assert!(
        g_sh.vjp(outs[0], ss, &[sx]).is_err(),
        "mutation check failed: mismatched cotangent shape was not rejected"
    );
    Ok(())
}

fn eval_spec(
    spec: &crate::KernelSpec,
    dims: &[(&'static str, u32)],
    scalars: &[f32],
    inputs: &[(&[f32], &[u64])],
    out_shapes: &[&[u64]],
) -> Result<Vec<Vec<f32>>, String> {
    use crate::plan::{PlanBuilder, PlanStep, Sharding};
    use crate::target::State;
    use semantics::arena::{BlockLayout, ViewSpec};
    spec.validate()?;
    metal::emit_metal(spec)?;
    let bytes = tileir::emit_bytecode(spec, 100, tileir::TileIrVersion::V13_3)?;
    tileir::decode_header(&bytes)?;
    let mut b = PlanBuilder::new("eval");
    let mut reads = Vec::new();
    for (idx, &(_, sh)) in inputs.iter().enumerate() {
        let dt = spec.bufs[idx].dtype;
        let view = ViewSpec::contiguous(sh, u64::from(dt.bytes())).ok_or("bad view")?;
        let lay = match dt {
            DType::F16 | DType::Bf16 => BlockLayout::f16(),
            _ => BlockLayout::f32(),
        };
        let id;
        (b, id) = b.persistent(lay, view, Sharding::Replicated);
        reads.push(id);
    }
    let mut writes = Vec::new();
    for (oi, &sh) in out_shapes.iter().enumerate() {
        let dt = spec.bufs[inputs.len() + oi].dtype;
        let view = ViewSpec::contiguous(sh, u64::from(dt.bytes())).ok_or("bad out view")?;
        let lay = match dt {
            DType::F16 | DType::Bf16 => BlockLayout::f16(),
            _ => BlockLayout::f32(),
        };
        let id;
        (b, id) = b.persistent(lay, view, Sharding::Replicated);
        writes.push(id);
    }
    b = b.step(PlanStep::kernel(
        spec.name,
        0,
        dims.to_vec(),
        scalars.to_vec(),
        reads,
        writes.clone(),
        true,
    ));
    let plan = b.compile()?;
    let specs = vec![(spec.clone(), spec.schedule)];
    let mut st = State::new(Cpu, plan, &specs, vec![])?;
    for (idx, &(vals, _)) in inputs.iter().enumerate() {
        st.write_f32(crate::plan::ValId(idx as u32), vals)?;
    }
    let st = st.run()?;
    let mut out = Vec::new();
    for (oi, &sh) in out_shapes.iter().enumerate() {
        let n: usize = sh.iter().copied().product::<u64>() as usize;
        out.push(st.read_f32(writes[oi], n)?);
    }
    Ok(out)
}

#[test]
fn test_fusesynth() -> Result<(), String> {
    use super::SymSpec;
    use crate::{Dim, TileSchedule};
    // 1. SwiGLU forward + auto-VJP fused into 1 Map kernel each (F32 & BF16),
    //    checked against f64 central finite differences and Metal/TileIR codegen.
    let mut g = Graph::default();
    let gu = g.input(2, 6)?;
    let da = g.input(2, 3)?;
    let gate = g.slice(gu, 0, 3)?;
    let up = g.slice(gu, 3, 3)?;
    let one = g.scalar(1.0)?;
    let ng = g.unary(UnOp::Neg, gate)?;
    let eg = g.unary(UnOp::Exp, ng)?;
    let den = g.binary(BinOp::Add, one, eg)?;
    let sig = g.binary(BinOp::Div, one, den)?;
    let silu = g.binary(BinOp::Mul, gate, sig)?;
    let act = g.binary(BinOp::Mul, silu, up)?;
    let dgu = g.vjp(act, da, &[gu])?[0];
    let fwd_sp = g.fuse_map(
        &[gu],
        &[act],
        SymSpec {
            name: "swiglu_fwd",
            dims: vec!["t", "ff", "gu"],
            scalars: vec![],
            rows: Dim::Sym("t"),
            cols: Dim::Sym("ff"),
            col_dims: vec![(3, Dim::Sym("ff")), (6, Dim::Sym("gu"))],
            sched: TileSchedule::default(),
        },
    )?;
    let bwd_sp = g.fuse_map(
        &[gu, da],
        &[dgu],
        SymSpec {
            name: "swiglu_bwd",
            dims: vec!["t", "ff", "gu"],
            scalars: vec![],
            rows: Dim::Sym("t"),
            cols: Dim::Sym("gu"),
            col_dims: vec![(3, Dim::Sym("ff")), (6, Dim::Sym("gu"))],
            sched: TileSchedule::default(),
        },
    )?;
    // Verify parametric execution at a completely different shape (t=2, ff=4,
    // gu=8)!
    let gu_vals = vec![
        -1.5f32, 0.2, 1.3, -0.4, 0.7, -1.1, 0.9, 0.5, 0.8, -0.3, 1.7, 0.6, -1.2, 0.4, -0.8, 1.1,
    ];
    let da_vals = vec![0.4f32, -0.9, 0.7, -0.2, 1.1, -0.6, 0.3, 0.8];
    let got_fwd = eval_spec(
        &fwd_sp,
        &[("t", 2), ("ff", 4), ("gu", 8)],
        &[],
        &[(&gu_vals, &[2, 8])],
        &[&[2, 4]],
    )?;
    let got_bwd = eval_spec(
        &bwd_sp,
        &[("t", 2), ("ff", 4), ("gu", 8)],
        &[],
        &[(&gu_vals, &[2, 8]), (&da_vals, &[2, 4])],
        &[&[2, 8]],
    )?;
    let silu64 = |x: f64| x / (1.0 + (-x).exp());
    let h = 1.0e-6;
    for r in 0..2 {
        for c in 0..4 {
            let gv = f64::from(gu_vals[r * 8 + c]);
            let uv = f64::from(gu_vals[r * 8 + 4 + c]);
            let dv = f64::from(da_vals[r * 4 + c]);
            let want_f = silu64(gv) * uv;
            assert!((f64::from(got_fwd[0][r * 4 + c]) - want_f).abs() < 1e-5);
            let want_dg = dv * uv * (silu64(gv + h) - silu64(gv - h)) / (2.0 * h);
            let want_du = dv * silu64(gv);
            assert!(
                (f64::from(got_bwd[0][r * 8 + c]) - want_dg).abs() < 1e-5,
                "dg[{r},{c}]: got={} want={want_dg}",
                got_bwd[0][r * 8 + c]
            );
            assert!(
                (f64::from(got_bwd[0][r * 8 + 4 + c]) - want_du).abs() < 1e-5,
                "du[{r},{c}]: got={} want={want_du}",
                got_bwd[0][r * 8 + 4 + c]
            );
        }
    }

    // 2. RMSNorm forward + auto-VJP fused into 1 RowReduce kernel each!
    let mut gr = Graph::default();
    let x = gr.input(2, 4)?;
    let w = gr.input(1, 4)?;
    let dy = gr.input(2, 4)?;
    let ss_in = gr.input(2, 1)?;
    let inv_n = gr.param(0)?;
    let eps = gr.param(1)?;
    let sq = gr.binary(BinOp::Mul, x, x)?;
    let ss = gr.reduce(ReduceOp::Sum, Axis::Cols, sq)?;
    let ms = gr.binary(BinOp::Mul, ss, inv_n)?;
    let var = gr.binary(BinOp::Add, ms, eps)?;
    let ir = gr.unary(UnOp::Rsqrt, var)?;
    let xn = gr.binary(BinOp::Mul, x, ir)?;
    let y = gr.binary(BinOp::Mul, xn, w)?;
    let rms_fwd = gr.fuse_red(
        &[x, w],
        ss,
        &[y],
        &[],
        SymSpec {
            name: "rms_norm",
            dims: vec!["m", "n"],
            scalars: vec!["inv_n", "eps"],
            rows: Dim::Sym("m"),
            cols: Dim::Sym("n"),
            col_dims: vec![],
            sched: TileSchedule::default(),
        },
    )?;
    let dx = gr.vjp(y, dy, &[x])?[0];
    let dot = gr.find_fold(dx, &[ss])?;
    let rms_bwd = gr.fuse_red(
        &[x, w, dy, ss_in],
        dot,
        &[dx],
        &[(ss, ss_in)],
        SymSpec {
            name: "rms_tangent",
            dims: vec!["m", "n"],
            scalars: vec!["inv_n", "eps"],
            rows: Dim::Sym("m"),
            cols: Dim::Sym("n"),
            col_dims: vec![],
            sched: TileSchedule::default(),
        },
    )?;
    let xv = vec![0.8f32, -1.2, 0.5, 1.4, -0.7, 0.3, 1.9, -0.6];
    let wv = vec![1.1f32, 0.9, -0.8, 1.3];
    let dyv = vec![0.5f32, -0.4, 1.2, -0.3, 0.8, 0.6, -0.9, 0.2];
    let rf = eval_spec(
        &rms_fwd,
        &[("m", 2), ("n", 4)],
        &[0.25, 1e-5],
        &[(&xv, &[2, 4]), (&wv, &[4])],
        &[&[2], &[2, 4]],
    )?;
    let rb = eval_spec(
        &rms_bwd,
        &[("m", 2), ("n", 4)],
        &[0.25, 1e-5],
        &[(&xv, &[2, 4]), (&wv, &[4]), (&dyv, &[2, 4]), (&rf[0], &[2])],
        &[&[2], &[2, 4]],
    )?;
    let obj = |xs: &[f64]| -> f64 {
        let mut tot = 0.0;
        for r in 0..2 {
            let s: f64 = (0..4).map(|c| xs[r * 4 + c] * xs[r * 4 + c]).sum();
            let inv = 1.0 / (s * 0.25 + 1e-5).sqrt();
            for c in 0..4 {
                tot += xs[r * 4 + c] * inv * f64::from(wv[c]) * f64::from(dyv[r * 4 + c]);
            }
        }
        tot
    };
    let mut xs64: Vec<f64> = xv.iter().map(|&v| f64::from(v)).collect();
    for i in 0..8 {
        let orig = xs64[i];
        xs64[i] = orig + h;
        let hi = obj(&xs64);
        xs64[i] = orig - h;
        let lo = obj(&xs64);
        xs64[i] = orig;
        let fd = (hi - lo) / (2.0 * h);
        assert!(
            (f64::from(rb[1][i]) - fd).abs() < 2e-5,
            "rms_bwd[{i}]: got={} fd={fd}",
            rb[1][i]
        );
    }

    // 3. Disjoint multi-slice Pair (e.g. mhc_site [4, 16, 4] layout) and emit_into.
    let mut gm = Graph::default();
    let raw = gm.input(2, 24)?;
    let s0 = gm.slice(raw, 0, 4)?;
    let s1 = gm.slice(raw, 4, 16)?;
    let s2 = gm.slice(raw, 20, 4)?;
    let p0 = gm.unary(UnOp::Tanh, s0)?;
    let c_half = gm.scalar(0.5)?;
    let c_two = gm.scalar(2.0)?;
    let p1 = gm.binary(BinOp::Mul, s1, c_half)?;
    let p2 = gm.binary(BinOp::Mul, s2, c_two)?;
    let p01 = gm.pair(p0, p1)?;
    let out = gm.pair(p01, p2)?;
    let seed = gm.input(2, 24)?;
    let d_raw = gm.vjp(out, seed, &[raw])?[0];
    let sp_m = gm.fuse_map(
        &[raw, seed],
        &[d_raw],
        SymSpec {
            name: "slice_pair",
            dims: vec!["t"],
            scalars: vec![],
            rows: Dim::Sym("t"),
            cols: Dim::Lit(24),
            col_dims: vec![],
            sched: TileSchedule::default(),
        },
    )?;
    let raw_v: Vec<f32> = (0..48).map(|i| (i as f32) * 0.07 - 1.5).collect();
    let seed_v: Vec<f32> = (0..48)
        .map(|i| ((i * 3) as f32 % 7.0) * 0.2 - 0.6)
        .collect();
    let got_m = eval_spec(
        &sp_m,
        &[("t", 2)],
        &[],
        &[(&raw_v, &[2, 24]), (&seed_v, &[2, 24])],
        &[&[2, 24]],
    )?;
    for r in 0..2 {
        for c in 0..24 {
            let rv = f64::from(raw_v[r * 24 + c]);
            let sv = f64::from(seed_v[r * 24 + c]);
            let want = if c < 4 {
                sv * (1.0 - rv.tanh() * rv.tanh())
            } else if c < 20 {
                sv * 0.5
            } else {
                sv * 2.0
            };
            assert!(
                (f64::from(got_m[0][r * 24 + c]) - want).abs() < 1e-5,
                "slice_pair[{r},{c}]: got={} want={want}",
                got_m[0][r * 24 + c]
            );
        }
    }

    // 4. emit_into embeds a Graph + KaczPolicy cleanly inside an existing
    //    PlanBuilder.
    let mut ge = Graph::default();
    let ex = ge.input(3, 4)?;
    let ew = ge.input(4, 2)?;
    let edual = ge.input(2, 4)?;
    let es = ge.input(3, 2)?;
    let ey = ge.dot(GemmOp::Nn, ex, ew)?;
    let kz = KaczPolicy::new().bind_dual(ew, edual);
    let eg = ge.vjp_with(ey, es, &[ex, ew], &kz)?;
    let mut pb = crate::plan::PlanBuilder::new("host");
    let mut ids = Vec::new();
    for sh in [&[3u64, 4][..], &[4, 2], &[2, 4], &[3, 2]] {
        let v = semantics::arena::ViewSpec::contiguous(sh, 4).ok_or("view")?;
        let id;
        (pb, id) = pb.persistent(
            semantics::arena::BlockLayout::f32(),
            v,
            crate::plan::Sharding::Replicated,
        );
        ids.push(id);
    }
    let mut specs = Vec::new();
    let (pb, out_ids) = ge.emit_into(
        pb,
        &mut specs,
        &[(ex, ids[0]), (ew, ids[1]), (edual, ids[2]), (es, ids[3])],
        &[ey, eg[0], eg[1]],
        Recipe::Sink,
        TileSchedule::default(),
    )?;
    assert_eq!(out_ids.len(), 3);
    let cp = pb.compile()?;
    let wt_leaks = cp
        .steps
        .iter()
        .filter(|s| {
            matches!(s.op, PlanOp::Kernel { spec_idx, .. }
                if matches!(specs[spec_idx].0.pattern, Pattern::Gemm { trans_b: true, .. }))
        })
        .count();
    assert_eq!(wt_leaks, 0, "emit_into KaczPolicy leaked W^T GEMM");
    Ok(())
}

#[test]
fn test_unfusedpair() -> Result<(), String> {
    // Single-row unfused Op::Pair([1, 2], [1, 3]) -> [1, 5]
    let mut g1 = Graph::default();
    let a1 = g1.input(1, 2)?;
    let b1 = g1.input(1, 3)?;
    let p1 = g1.pair(a1, b1)?;
    let m1 = g1.lower(&[p1], Default::default())?;
    let av1 = vec![10.0f32, 20.0];
    let bv1 = vec![30.0f32, 40.0, 50.0];
    for recipe in [Recipe::Separate, Recipe::Fuse, Recipe::Sink] {
        let ex = m1.graph.clone().compile(recipe)?;
        for (spec, _) in &ex.specs {
            spec.validate()?;
            metal::emit_metal(spec)?;
        }
        let out = m1.run(Cpu, recipe, &[av1.clone(), bv1.clone()])?;
        assert_eq!(out[0], vec![10.0, 20.0, 30.0, 40.0, 50.0]);
    }

    // Multi-row unfused Op::Pair([3, 2], [3, 4]) -> [3, 6] plus Fill + self-pair
    let mut g2 = Graph::default();
    let a2 = g2.input(3, 2)?;
    let b2 = g2.input(3, 4)?;
    let p2 = g2.pair(a2, b2)?;
    let f2 = g2.fill([3, 1], -7.0)?;
    let pf = g2.pair(f2, a2)?;
    let ps = g2.pair(a2, a2)?;
    let m2 = g2.lower(&[p2, pf, ps], Default::default())?;
    let av2: Vec<f32> = (1..=6).map(|v| v as f32).collect();
    let bv2: Vec<f32> = (101..=112).map(|v| v as f32).collect();
    let want_p2 = vec![
        1.0, 2.0, 101.0, 102.0, 103.0, 104.0, 3.0, 4.0, 105.0, 106.0, 107.0, 108.0, 5.0, 6.0,
        109.0, 110.0, 111.0, 112.0,
    ];
    let want_pf = vec![-7.0, 1.0, 2.0, -7.0, 3.0, 4.0, -7.0, 5.0, 6.0];
    let want_ps = vec![1.0, 2.0, 1.0, 2.0, 3.0, 4.0, 3.0, 4.0, 5.0, 6.0, 5.0, 6.0];
    for recipe in [Recipe::Separate, Recipe::Fuse, Recipe::Sink] {
        let out = m2.run(Cpu, recipe, &[av2.clone(), bv2.clone()])?;
        assert_eq!(out[0], want_p2, "pair multi-row {recipe:?}");
        assert_eq!(out[1], want_pf, "pair fill {recipe:?}");
        assert_eq!(out[2], want_ps, "pair self {recipe:?}");
    }
    Ok(())
}
