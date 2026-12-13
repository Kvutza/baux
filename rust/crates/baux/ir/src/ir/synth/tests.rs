use super::{Axis, Graph, Module, Recipe};
use crate::target::Cpu;
use crate::{BinOp, FpMode, GemmOp, ReduceOp, UnOp, metal, tileir};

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
