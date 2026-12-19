//! Optimizer-only timings. Analytic model backward and generation are excluded.
use super::{
    Shape, Step,
    metal::{Muon, Workspace},
};
use baux::apple_gpu::{Runtime, gpu_seconds};
use baux::artifact::json::{Value, json};
use metal::{Buffer, CommandBufferRef, MTLCommandBufferStatus};
use std::path::{Path, PathBuf};
use std::time::Instant;

/// Commit, wait, and require successful completion.
fn finish(command: &CommandBufferRef, message: impl Into<String>) -> Result<(), String> {
    command.commit();
    command.wait_until_completed();
    if command.status() != MTLCommandBufferStatus::Completed {
        return Err(message.into());
    }
    Ok(())
}

/// First `count` BF16 words of a shared-memory buffer.
fn halves(buffer: &Buffer, count: usize) -> &[u16] {
    // SAFETY: probe buffers are shared-storage allocations of at least `count`
    // words.
    unsafe { std::slice::from_raw_parts(buffer.contents().cast::<u16>(), count) }
}

pub fn measure() -> Result<Value, String> {
    let runtime = Runtime::shared()?;
    let mut records = Vec::new();
    for (rows, cols, batch) in [(32, 48, 2), (512, 640, 5), (512, 512, 65)] {
        let shape = Shape::new(rows, cols, batch)?;
        let count = shape.elements();
        let weights = runtime.buffer_with(&vec![0x3800u16; count]);
        let gradient = runtime.buffer::<f32>(count);
        let mut optimizer = Muon::new(shape, &weights, 0)?;
        let mut workspace = Workspace::new(shape)?;
        for repeat in 0..4 {
            // A fixed arithmetic fixture, not a model gradient or training
            // result.
            let values =
                unsafe { std::slice::from_raw_parts_mut(gradient.contents().cast::<f32>(), count) };
            for (index, value) in values.iter_mut().enumerate() {
                *value = ((index * 17 + index / 7) % 127) as f32 / 127.0 - 0.5;
            }
            let command = runtime.queue.new_command_buffer();
            let start = Instant::now();
            optimizer.encode(
                &mut workspace,
                command,
                &weights,
                0,
                &gradient,
                0,
                Step::default(),
            )?;
            let encode_ms = start.elapsed().as_secs_f64() * 1000.0;
            finish(command, "Muon probe GPU execution failed")?;
            let wall_ms = start.elapsed().as_secs_f64() * 1000.0;
            let values = halves(&weights, count);
            let invalid = values
                .iter()
                .filter(|value| **value & 0x7c00 == 0x7c00)
                .count();
            records.push(json!({
                "rows": rows,
                "cols": cols,
                "batch": batch,
                "repeat": repeat,
                "warmup": repeat == 0,
                "encode-ms": encode_ms,
                "wall-ms": wall_ms,
                "gpu-ms": gpu_seconds(command).map(|s| s * 1000.0),
                "state-bytes": optimizer.state_bytes(),
                "workspace-bytes": workspace.bytes(),
                "invalid-weights": invalid,
            }));
        }
    }
    Ok(json!({
        "schema": "baux.muon-kernels.v1",
        "hardware": runtime.device.name(),
        "variant": "polar-express-5",
        "full-training-loop": false,
        "gradient": "fixed-arithmetic-fixture",
        "records": records,
        "parity": verify()?,
    }))
}

pub fn verify() -> Result<Value, String> {
    use super::reference;
    let runtime = Runtime::shared()?;
    let mut records = Vec::new();
    for (rows, cols) in [(3, 5), (5, 3), (8, 8)] {
        let shape = Shape::new(rows, cols, 2)?;
        let count = shape.elements();
        let weights = runtime.buffer_with(&vec![0x3800u16; count]);
        let mut workspace = Workspace::new(shape)?;
        let mut optimizer = Muon::new(shape, &weights, 0)?;
        let mut expected = vec![0.5f64; count];
        let mut momentum = vec![0.0f64; count];
        for round in 0..4 {
            let fixture = reference::fixture(shape, round);
            let gradient = runtime.buffer_with(&fixture);
            let step = Step {
                decay: 0.01,
                ..Step::default()
            };
            reference::muon(shape, &mut expected, &mut momentum, &fixture, step);
            let command = runtime.queue.new_command_buffer();
            optimizer.encode(&mut workspace, command, &weights, 0, &gradient, 0, step)?;
            finish(command, "Muon parity GPU command failed")?;
            let actual = halves(&weights, count);
            records.push(json!({"optimizer":"muon","rows":rows,"cols":cols,"round":round,"max-abs-error":reference::error(actual,&expected)?}));
        }
    }
    verify_adam(&runtime, &mut records)?;
    verify_vs(&runtime, &mut records)?;
    check_locks(&repo_root())?;
    Ok(json!({"reference":"fp64","tolerance":0.001,"passed":true,"records":records}))
}

fn repo_root() -> PathBuf {
    let mut cur = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    while !cur.join("research/upstream").exists() {
        if let Some(parent) = cur.parent() {
            cur = parent.to_path_buf();
        } else {
            return PathBuf::from(".");
        }
    }
    cur
}

fn check_locks(root: &Path) -> Result<(), String> {
    let muon_dir = root.join(".cache/baux/upstream/Muon");
    let polar_dir = root.join(".cache/baux/upstream/PolarExpress");
    let mhc_dir = root.join(".cache/baux/upstream/mHC");
    if muon_dir.exists() && polar_dir.exists() && mhc_dir.exists() {
        baux::artifact::merkle::verify_lock(root, "muon", None)?;
        baux::artifact::merkle::verify_lock(root, "polar_express", None)?;
        baux::artifact::merkle::verify_lock(root, "mhc", None)?;
        baux::artifact::merkle::verify_lock(root, "acme", None)?;
    }
    Ok(())
}

#[test]
fn upstream_locks() -> Result<(), String> {
    let root = repo_root();
    check_locks(&root)
}

fn verify_adam(runtime: &Runtime, records: &mut Vec<Value>) -> Result<(), String> {
    use super::{metal::Adam, reference};
    let shape = Shape::new(4, 8, 2)?;
    let count = shape.elements();
    let weights = runtime.buffer_with(&vec![0x3800u16; count]);
    let mut optimizer = Adam::new(&weights, 0, count as u32)?;
    let mut expected = vec![0.5f64; count];
    let mut first = vec![0.0f64; count];
    let mut second = vec![0.0f64; count];
    for round in 0..4 {
        let fixture = reference::fixture(shape, round);
        let gradient = runtime.buffer_with(&fixture);
        let step = Step {
            rate: 0.001,
            momentum: 0.9,
            decay: 0.01,
            ..Step::default()
        };
        reference::adam(
            &mut expected,
            &mut first,
            &mut second,
            &fixture,
            step.adam(round as u32 + 1)?,
        );
        let command = runtime.queue.new_command_buffer();
        optimizer.encode(command, &weights, 0, &gradient, 0, step)?;
        finish(command, "AdamW parity GPU command failed")?;
        let actual = halves(&weights, count);
        records.push(json!({"optimizer":"adamw","round":round,"max-abs-error":reference::error(actual,&expected)?}));
    }
    Ok(())
}

fn check_vs(runtime: &Runtime, records: &mut Vec<Value>) -> Result<(), String> {
    use super::{metal::MuonVs, reference};
    for (rows, cols, batch) in [(3, 5, 2), (5, 3, 2), (8, 8, 2), (17, 29, 2), (29, 17, 2)] {
        let shape = Shape::new(rows, cols, batch)?;
        let count = shape.elements();
        let weights = runtime.buffer_with(&vec![0x3800u16; count]);
        let mut workspace = Workspace::new(shape)?;
        let mut optimizer = MuonVs::new(shape, &weights, 0)?;
        let mut expected = vec![0.5f64; count];
        let mut momentum = vec![0.0f64; count];
        let mut variance = vec![0.0f64; count];
        for round in 0..4 {
            let fixture = reference::skewed(shape, round);
            let gradient = runtime.buffer_with(&fixture);
            let step = Step {
                decay: 0.01,
                ..Step::muon_vs()
            };
            reference::muon_vs(
                shape,
                &mut expected,
                &mut momentum,
                &mut variance,
                &fixture,
                step.variance_step(round as u32 + 1)?,
            );
            let command = runtime.queue.new_command_buffer();
            optimizer.encode(&mut workspace, command, &weights, 0, &gradient, 0, step)?;
            finish(command, "MuonVs parity GPU command failed")?;
            let actual = halves(&weights, count);
            records.push(json!({"optimizer":"muon-vs","rows":rows,"cols":cols,"batch":batch,"round":round,"max-abs-error":reference::error(actual,&expected)?}));
        }
    }
    Ok(())
}

fn check_meq(runtime: &Runtime, records: &mut Vec<Value>) -> Result<(), String> {
    use super::{metal::MeqMatrix, reference};
    let (arows, acols) = (17u32, 37u32);
    let acount = (arows * acols) as usize;
    let aweights = runtime.buffer_with(&vec![0x3800u16; acount]);
    let mut ameq = MeqMatrix::new(arows, acols, &aweights, 0)?;
    let mut aexp = vec![0.5f64; acount];
    let mut amom = vec![0.0f64; acount];
    for round in 0..4 {
        let mut grad = vec![0.0f32; acount];
        for r in 0..arows as usize {
            for c in 1..acols as usize {
                let s = ((r * 31 + c * 17 + round * 13) % 97) as f32 / 97.0 - 0.5;
                grad[r * acols as usize + c] = s * (1.0 + 0.1 * c as f32);
            }
        }
        let gbuf = runtime.buffer_with(&grad);
        let step = Step {
            decay: 0.01,
            ..Step::muon_vs()
        };
        reference::meq_matrix(
            arows as usize,
            acols as usize,
            &mut aexp,
            &mut amom,
            &grad,
            step,
        );
        let command = runtime.queue.new_command_buffer();
        ameq.encode(command, &aweights, 0, &gbuf, 0, step)?;
        finish(command, "MeqMatrix parity GPU command failed")?;
        let actual = halves(&aweights, acount);
        records.push(json!({"optimizer":"meq-matrix","rows":arows,"cols":acols,"round":round,"max-abs-error":reference::error(actual,&aexp)?}));
    }
    Ok(())
}

fn check_vec(runtime: &Runtime, records: &mut Vec<Value>) -> Result<(), String> {
    use super::{metal::MeqVector, reference};
    let vcount = 10_003usize;
    let vweights = runtime.buffer_with(&vec![0x3800u16; vcount]);
    let mut vmeq = MeqVector::new(&vweights, 0, vcount as u32)?;
    let mut vexp = vec![0.5f64; vcount];
    let mut vmom = vec![0.0f64; vcount];
    for round in 0..4 {
        let grad: Vec<f32> = if round == 0 {
            vec![0.0; vcount]
        } else {
            (0..vcount)
                .map(|i| ((i * 19 + round * 41) % 127) as f32 / 127.0 - 0.5)
                .collect()
        };
        let gbuf = runtime.buffer_with(&grad);
        let step = Step {
            decay: 0.01,
            ..Step::muon_vs()
        };
        reference::meq_vector(&mut vexp, &mut vmom, &grad, step);
        let command = runtime.queue.new_command_buffer();
        vmeq.encode(command, &vweights, 0, &gbuf, 0, step)?;
        finish(command, "MeqVector parity GPU command failed")?;
        let actual = halves(&vweights, vcount);
        records.push(json!({"optimizer":"meq-vector","count":vcount,"round":round,"max-abs-error":reference::error(actual,&vexp)?}));
    }
    Ok(())
}

fn verify_vs(runtime: &Runtime, records: &mut Vec<Value>) -> Result<(), String> {
    check_vs(runtime, records)?;
    check_meq(runtime, records)?;
    check_vec(runtime, records)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::muon::{
        AuxMatrixSlice, MatrixSlice, Optimizer, POLAR, VectorSlice,
        metal::{Adam, MuonVs},
        reference,
    };

    fn floats(value: &Value) -> Vec<f64> {
        value
            .as_seq()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect()
    }

    fn check_remez(remez: &Value) {
        let raw = remez["paper_raw_coefficients"].as_seq().unwrap();
        let polar = remez["paper_polar_coefficients"].as_seq().unwrap();
        let repo_raw = remez["repo_raw_coefficients"].as_seq().unwrap();
        let repo = remez["repo_coefficients"].as_seq().unwrap();
        assert_eq!(raw.len(), POLAR.len());
        assert_eq!(polar.len(), POLAR.len());
        let s1 = 1.01_f32;
        let s3 = s1 * s1 * s1;
        let s5 = s3 * s1 * s1;
        for (idx, coeff) in POLAR.iter().enumerate() {
            let r = floats(&raw[idx]);
            let p = floats(&polar[idx]);
            assert!((coeff.a - (r[0] as f32 / s1)).abs() < 1e-6);
            assert!((coeff.b - (r[1] as f32 / s3)).abs() < 1e-6);
            assert!((coeff.c - (r[2] as f32 / s5)).abs() < 1e-6);
            assert!((f64::from(coeff.a) - p[0]).abs() < 1e-6);
            assert!((f64::from(coeff.b) - p[1]).abs() < 1e-6);
            assert!((f64::from(coeff.c) - p[2]).abs() < 1e-6);
            let rr = floats(&repo_raw[idx]);
            let rc = floats(&repo[idx]);
            let factor = if idx + 1 < POLAR.len() { 1.01 } else { 1.0 };
            assert!((rc[0] - rr[0] / factor).abs() < 1e-12);
            assert!((rc[1] - rr[1] / factor.powi(3)).abs() < 1e-12);
            assert!((rc[2] - rr[2] / factor.powi(5)).abs() < 1e-12);
        }
    }

    fn check_case(runtime: &Runtime, case: &Value) -> Result<(), String> {
        let rows = case["rows"].as_u64().unwrap() as u32;
        let cols = case["cols"].as_u64().unwrap() as u32;
        let batch = case["batch"].as_u64().unwrap() as u32;
        let shape = Shape::new(rows, cols, batch)?;
        let count = shape.elements();
        let weights = runtime.buffer_with(&vec![0x3800u16; count]);
        let mut workspace = Workspace::new(shape)?;
        let mut optimizer = Muon::new(shape, &weights, 0)?;
        let mut expected = vec![0.5f64; count];
        let mut momentum = vec![0.0f64; count];
        let step = Step {
            rate: case["rate"].as_f64().unwrap() as f32,
            momentum: case["momentum"].as_f64().unwrap() as f32,
            decay: case["decay"].as_f64().unwrap() as f32,
            epsilon: case["epsilon"].as_f64().unwrap() as f32,
            ..Step::default()
        };
        for round in case["rounds"].as_seq().unwrap() {
            let grad: Vec<f32> = floats(&round["gradient"])
                .into_iter()
                .map(|v| v as f32)
                .collect();
            let target = floats(&round["weights"]);
            let target_mom = floats(&round["momentum"]);
            let traj = round["trajectory"].as_seq().unwrap();
            assert_eq!(traj.len(), 5);
            let step5 = floats(&traj[4]);
            let fp64 = floats(&round["polar_fp64"]);
            let bf16 = floats(&round["polar_bf16"]);
            for (&s5, &f64v) in step5.iter().zip(&fp64) {
                assert!((s5 - f64v).abs() < 1e-4);
            }
            for (&s5, &b16) in step5.iter().zip(&bf16) {
                assert!((s5 - b16).abs() < 0.15);
            }
            reference::muon(shape, &mut expected, &mut momentum, &grad, step);
            for (&a, &e) in expected.iter().zip(&target) {
                assert!((a - e).abs() < 1e-6, "muon weight diff: {a} vs {e}");
            }
            for (&a, &e) in momentum.iter().zip(&target_mom) {
                assert!((a - e).abs() < 1e-6, "muon momentum diff: {a} vs {e}");
            }
            let grad_buf = runtime.buffer_with(&grad);
            let command = runtime.queue.new_command_buffer();
            optimizer.encode(&mut workspace, command, &weights, 0, &grad_buf, 0, step)?;
            finish(command, "upstream Muon parity GPU command failed")?;
            let actual = halves(&weights, count);
            reference::error(actual, &target)?;
        }
        Ok(())
    }

    fn check_adam(runtime: &Runtime, case: &Value) -> Result<(), String> {
        let rows = case["rows"].as_u64().unwrap() as u32;
        let cols = case["cols"].as_u64().unwrap() as u32;
        let batch = case["batch"].as_u64().unwrap() as u32;
        let shape = Shape::new(rows, cols, batch)?;
        let count = shape.elements();
        let weights = runtime.buffer_with(&vec![0x3800u16; count]);
        let mut optimizer = Adam::new(&weights, 0, count as u32)?;
        let mut expected = vec![0.5f64; count];
        let mut first = vec![0.0f64; count];
        let mut second = vec![0.0f64; count];
        let step = Step {
            rate: case["rate"].as_f64().unwrap() as f32,
            momentum: case["momentum"].as_f64().unwrap() as f32,
            beta2: case["beta2"].as_f64().unwrap() as f32,
            decay: case["decay"].as_f64().unwrap() as f32,
            epsilon: case["epsilon"].as_f64().unwrap() as f32,
            ..Step::default()
        };
        for (idx, round) in case["rounds"].as_seq().unwrap().iter().enumerate() {
            let grad: Vec<f32> = floats(&round["gradient"])
                .into_iter()
                .map(|v| v as f32)
                .collect();
            let target = floats(&round["weights"]);
            reference::adam(
                &mut expected,
                &mut first,
                &mut second,
                &grad,
                step.adam(idx as u32 + 1)?,
            );
            for (&a, &e) in expected.iter().zip(&target) {
                assert!((a - e).abs() < 1e-6, "adam weight diff: {a} vs {e}");
            }
            let grad_buf = runtime.buffer_with(&grad);
            let command = runtime.queue.new_command_buffer();
            optimizer.encode(command, &weights, 0, &grad_buf, 0, step)?;
            finish(command, "upstream AdamW parity GPU command failed")?;
            let actual = halves(&weights, count);
            reference::error(actual, &target)?;
        }
        Ok(())
    }

    /// Differential parity against pinned upstream `PolarExpress`
    /// (`optimal_quintic`, `optimal_composition`, `PolarExpress`) and `Muon`
    /// (`muon_update`, `adam_update`).
    ///
    /// # Academic & Open-Source Attribution
    /// - **Polar Express Paper**: Noah Amsel, David Persson, Christopher Musco,
    ///   and Robert M. Gower, *"The Polar Express: Optimal Matrix Sign Methods and
    ///   Their Application to the Muon Algorithm"*, arXiv:2505.16932v2 (Algorithm
    ///   1); upstream PyTorch implementation in <https://github.com/NoahAmsel/PolarExpress>
    ///   (`polar_express.py`, commit
    ///   `f717e2c6b3ef6f67a5e00ab7f5371a85377e6fbe`).
    /// - **Muon Optimizer**: Keller Jordan et al., *"Muon: An optimizer for hidden
    ///   layers in neural networks"*, <https://github.com/KellerJordan/Muon>
    ///   (`muon.py`, commit `f98f1cacc0263b04290753e32be8d498c1efc806`).
    #[test]
    fn upstream_polar() -> Result<(), String> {
        metal::objc::rc::autoreleasepool(|| {
            let polar_lock: Value =
                baux::artifact::toml::from_str(include_str!("polar_express.lock.toml")).unwrap();
            let muon_lock: Value =
                baux::artifact::toml::from_str(include_str!("muon.lock.toml")).unwrap();
            let data: Value =
                baux::artifact::toml::from_str(include_str!("fixtures.toml")).unwrap();
            assert_eq!(
                data["polar_revision"].as_str(),
                polar_lock["repository"]["revision"].as_str()
            );
            assert_eq!(
                data["muon_revision"].as_str(),
                muon_lock["repository"]["revision"].as_str()
            );
            check_remez(&data["remez"]);
            let runtime = Runtime::shared()?;
            for case in data["cases"].as_seq().unwrap() {
                check_case(&runtime, case)?;
            }
            check_adam(&runtime, &data["adam"])?;
            Ok(())
        })
    }

    fn check_muon(
        runtime: &Runtime,
        shape: Shape,
        ws_shape: Shape,
        rounds: usize,
    ) -> Result<(), String> {
        let count = shape.elements();
        let weights = runtime.buffer_with(&vec![0x3800u16; count]);
        let mut workspace = Workspace::new(ws_shape)?;
        let mut optimizer = Muon::new(shape, &weights, 0)?;
        let mut expected = vec![0.5f64; count];
        let mut momentum = vec![0.0f64; count];
        let step = Step {
            rate: 0.02,
            decay: 0.01,
            ..Step::default()
        };
        for round in 0..rounds {
            let mut fixture = reference::fixture(shape, round);
            // Zero batch 0 on odd rounds to verify per-batch norm & update
            // isolation.
            if shape.batch > 1 && round % 2 == 1 {
                let mat = (shape.rows * shape.cols) as usize;
                fixture[..mat].fill(0.0);
            }
            let gradient = runtime.buffer_with(&fixture);
            reference::muon(shape, &mut expected, &mut momentum, &fixture, step);
            let command = runtime.queue.new_command_buffer();
            optimizer.encode(&mut workspace, command, &weights, 0, &gradient, 0, step)?;
            finish(command, "Muon regression GPU command failed")?;
            let actual = halves(&weights, count);
            reference::error(actual, &expected)?;
        }
        Ok(())
    }

    #[test]
    fn verify_parity() -> Result<(), String> {
        metal::objc::rc::autoreleasepool(|| {
            let report = verify()?;
            assert_eq!(report["passed"].as_bool(), Some(true));
            Ok(())
        })
    }

    #[test]
    fn batch_shapes() -> Result<(), String> {
        metal::objc::rc::autoreleasepool(|| {
            let runtime = Runtime::shared()?;
            for (rows, cols, batch) in [
                (17, 29, 2),
                (29, 17, 2),
                (33, 33, 2),
                (65, 67, 2),
                (67, 65, 2),
                (128, 32, 3),
                (32, 128, 3),
                (8, 8, 65),
            ] {
                let shape = Shape::new(rows, cols, batch)?;
                check_muon(&runtime, shape, shape, 2)?;
            }
            // Exercise workspace chunking where bank batch exceeds workspace batch.
            let bank = Shape::new(17, 29, 5)?;
            let ws = Shape::new(17, 29, 2)?;
            check_muon(&runtime, bank, ws, 2)?;
            Ok(())
        })
    }

    #[test]
    fn adam_shapes() -> Result<(), String> {
        metal::objc::rc::autoreleasepool(|| {
            let runtime = Runtime::shared()?;
            let step = Step {
                rate: 0.01,
                momentum: 0.9,
                decay: 0.01,
                ..Step::default()
            };
            for count in [1u32, 3, 4, 7, 255, 256, 257, 4099] {
                let shape = Shape::new(1, count, 1)?;
                let weights = runtime.buffer_with(&vec![0x3800u16; count as usize]);
                let mut optimizer = Adam::new(&weights, 0, count)?;
                let mut expected = vec![0.5f64; count as usize];
                let mut first = vec![0.0f64; count as usize];
                let mut second = vec![0.0f64; count as usize];
                for round in 0..3 {
                    let fixture = reference::fixture(shape, round);
                    let gradient = runtime.buffer_with(&fixture);
                    reference::adam(
                        &mut expected,
                        &mut first,
                        &mut second,
                        &fixture,
                        step.adam(round as u32 + 1)?,
                    );
                    let command = runtime.queue.new_command_buffer();
                    optimizer.encode(command, &weights, 0, &gradient, 0, step)?;
                    finish(
                        command,
                        format!("AdamW regression failed for count={count}"),
                    )?;
                    let actual = halves(&weights, count as usize);
                    reference::error(actual, &expected)?;
                }
            }
            Ok(())
        })
    }

    #[test]
    fn multi_bank() -> Result<(), String> {
        metal::objc::rc::autoreleasepool(|| {
            let runtime = Runtime::shared()?;
            let m0 = Shape::new(17, 9, 2)?;
            let m1 = Shape::new(9, 19, 3)?;
            let v0 = 13u32;
            let v1 = 259u32;
            let align = |elems: usize| (elems + 1) & !1;
            let off_m0 = 0usize;
            let off_m1 = off_m0 + align(m0.elements());
            let off_v0 = off_m1 + align(m1.elements());
            let off_v1 = off_v0 + align(v0 as usize);
            let total = off_v1 + align(v1 as usize);

            let matrices = [
                MatrixSlice::new((off_m0 * 2) as u64, m0.rows, m0.cols, m0.batch)?,
                MatrixSlice::new((off_m1 * 2) as u64, m1.rows, m1.cols, m1.batch)?,
            ];
            let vectors = [
                VectorSlice::new((off_v0 * 2) as u64, v0),
                VectorSlice::new((off_v1 * 2) as u64, v1),
            ];

            // 1. Single-encoder Muon (matrices) + AdamW (vectors) multi-bank pass.
            let weights = runtime.buffer_with(&vec![0x3800u16; total]);
            let mut opt = Optimizer::new(&weights, &matrices, &vectors, (17, 19, 3))?;
            let mut exp_m0 = vec![0.5f64; m0.elements()];
            let mut mom_m0 = vec![0.0f64; m0.elements()];
            let mut exp_m1 = vec![0.5f64; m1.elements()];
            let mut mom_m1 = vec![0.0f64; m1.elements()];
            let mut exp_v0 = vec![0.5f64; v0 as usize];
            let mut f_v0 = vec![0.0f64; v0 as usize];
            let mut s_v0 = vec![0.0f64; v0 as usize];
            let mut exp_v1 = vec![0.5f64; v1 as usize];
            let mut f_v1 = vec![0.0f64; v1 as usize];
            let mut s_v1 = vec![0.0f64; v1 as usize];
            for round in 0..3 {
                let mut grad = vec![0.0f32; total];
                let gm0 = reference::fixture(m0, round);
                let gm1 = reference::fixture(m1, round + 1);
                let gv0 = reference::fixture(Shape::new(1, v0, 1)?, round + 2);
                let gv1 = reference::fixture(Shape::new(1, v1, 1)?, round + 3);
                grad[off_m0..off_m0 + m0.elements()].copy_from_slice(&gm0);
                grad[off_m1..off_m1 + m1.elements()].copy_from_slice(&gm1);
                grad[off_v0..off_v0 + v0 as usize].copy_from_slice(&gv0);
                grad[off_v1..off_v1 + v1 as usize].copy_from_slice(&gv1);
                let grad_buf = runtime.buffer_with(&grad);
                reference::muon(m0, &mut exp_m0, &mut mom_m0, &gm0, Step::muon());
                reference::muon(m1, &mut exp_m1, &mut mom_m1, &gm1, Step::muon());
                let astep = Step::adamw().adam(round as u32 + 1)?;
                reference::adam(&mut exp_v0, &mut f_v0, &mut s_v0, &gv0, astep);
                reference::adam(&mut exp_v1, &mut f_v1, &mut s_v1, &gv1, astep);
                let cmd = runtime.queue.new_command_buffer();
                opt.encode(cmd, &weights, &grad_buf)?;
                finish(cmd, "multi_bank Muon+AdamW GPU command failed")?;
                let actual = halves(&weights, total);
                reference::error(&actual[off_m0..off_m0 + m0.elements()], &exp_m0)?;
                reference::error(&actual[off_m1..off_m1 + m1.elements()], &exp_m1)?;
                reference::error(&actual[off_v0..off_v0 + v0 as usize], &exp_v0)?;
                reference::error(&actual[off_v1..off_v1 + v1 as usize], &exp_v1)?;
            }

            // 2. Single-encoder all-AdamW multi-bank pass.
            let weights = runtime.buffer_with(&vec![0x3800u16; total]);
            let mut opt = Optimizer::adamw(&weights, &matrices, &vectors)?;
            let mut exp_a = vec![0.5f64; m0.elements()];
            let mut fa = vec![0.0f64; m0.elements()];
            let mut sa = vec![0.0f64; m0.elements()];
            let mut exp_b = vec![0.5f64; v1 as usize];
            let mut fb = vec![0.0f64; v1 as usize];
            let mut sb = vec![0.0f64; v1 as usize];
            for round in 0..2 {
                let mut grad = vec![0.0f32; total];
                let ga = reference::fixture(m0, round + 4);
                let gb = reference::fixture(Shape::new(1, v1, 1)?, round + 5);
                grad[off_m0..off_m0 + m0.elements()].copy_from_slice(&ga);
                grad[off_v1..off_v1 + v1 as usize].copy_from_slice(&gb);
                let grad_buf = runtime.buffer_with(&grad);
                let astep = Step::adamw().adam(round as u32 + 1)?;
                reference::adam(&mut exp_a, &mut fa, &mut sa, &ga, astep);
                reference::adam(&mut exp_b, &mut fb, &mut sb, &gb, astep);
                let cmd = runtime.queue.new_command_buffer();
                opt.encode(cmd, &weights, &grad_buf)?;
                finish(cmd, "multi_bank AdamW GPU command failed")?;
                let actual = halves(&weights, total);
                reference::error(&actual[off_m0..off_m0 + m0.elements()], &exp_a)?;
                reference::error(&actual[off_v1..off_v1 + v1 as usize], &exp_b)?;
            }
            Ok(())
        })
    }

    #[test]
    fn bank_vs() -> Result<(), String> {
        metal::objc::rc::autoreleasepool(|| {
            let runtime = Runtime::shared()?;
            let m0 = Shape::new(17, 29, 2)?;
            let m1 = Shape::new(29, 17, 2)?;
            let (arows, acols) = (17u32, 37u32);
            let a_elems = (arows * acols) as usize;
            let v0 = 259u32;
            let pad = |n: usize| (n + 1) & !1;
            let off_m0 = 0usize;
            let off_m1 = off_m0 + pad(m0.elements());
            let off_aux = off_m1 + pad(m1.elements());
            let off_v0 = off_aux + pad(a_elems);
            let total = off_v0 + pad(v0 as usize);
            let weights = runtime.buffer_with(&vec![0x3800u16; total]);
            let matrices = [
                MatrixSlice::new((off_m0 * 2) as u64, m0.rows, m0.cols, m0.batch)?,
                MatrixSlice::new((off_m1 * 2) as u64, m1.rows, m1.cols, m1.batch)?,
            ];
            let aux = [AuxMatrixSlice::new((off_aux * 2) as u64, arows, acols)?];
            let vectors = [VectorSlice::new((off_v0 * 2) as u64, v0)];
            let mut opt = Optimizer::muon_vs(&weights, &matrices, &aux, &vectors, (29, 29, 2))?;
            let mut exp_m0 = vec![0.5f64; m0.elements()];
            let mut mom_m0 = vec![0.0f64; m0.elements()];
            let mut var_m0 = vec![0.0f64; m0.elements()];
            let mut exp_m1 = vec![0.5f64; m1.elements()];
            let mut mom_m1 = vec![0.0f64; m1.elements()];
            let mut var_m1 = vec![0.0f64; m1.elements()];
            let mut exp_aux = vec![0.5f64; a_elems];
            let mut mom_aux = vec![0.0f64; a_elems];
            let mut exp_v0 = vec![0.5f64; v0 as usize];
            let mut mom_v0 = vec![0.0f64; v0 as usize];
            let step = Step::muon_vs();
            for round in 0..3 {
                let mut g0 = reference::fixture(m0, round);
                for (idx, val) in g0.iter_mut().enumerate() {
                    *val *= 1.0 + 0.1 * ((idx % m0.cols as usize) as f32);
                }
                let mut g1 = reference::fixture(m1, round + 7);
                for (idx, val) in g1.iter_mut().enumerate() {
                    *val *= 1.0 + 0.1 * (((idx / m1.cols as usize) % m1.rows as usize) as f32);
                }
                let ga: Vec<f32> = (0..a_elems)
                    .map(|i| {
                        if i % acols as usize == 0 {
                            0.0
                        } else {
                            ((i * 23 + round * 19) % 101) as f32 / 101.0 - 0.5
                        }
                    })
                    .collect();
                let gv: Vec<f32> = (0..v0 as usize)
                    .map(|i| ((i * 13 + round * 29) % 109) as f32 / 109.0 - 0.5)
                    .collect();
                let mut grad = vec![0.0f32; total];
                grad[off_m0..off_m0 + m0.elements()].copy_from_slice(&g0);
                grad[off_m1..off_m1 + m1.elements()].copy_from_slice(&g1);
                grad[off_aux..off_aux + a_elems].copy_from_slice(&ga);
                grad[off_v0..off_v0 + v0 as usize].copy_from_slice(&gv);
                let grad_buf = runtime.buffer_with(&grad);
                let vstep = step.variance_step(round as u32 + 1)?;
                reference::muon_vs(m0, &mut exp_m0, &mut mom_m0, &mut var_m0, &g0, vstep);
                reference::muon_vs(m1, &mut exp_m1, &mut mom_m1, &mut var_m1, &g1, vstep);
                reference::meq_matrix(
                    arows as usize,
                    acols as usize,
                    &mut exp_aux,
                    &mut mom_aux,
                    &ga,
                    step,
                );
                reference::meq_vector(&mut exp_v0, &mut mom_v0, &gv, step);
                let cmd = runtime.queue.new_command_buffer();
                opt.encode(cmd, &weights, &grad_buf)?;
                finish(cmd, "multi_bank_muon_vs GPU command failed")?;
                let actual = halves(&weights, total);
                reference::error(&actual[off_m0..off_m0 + m0.elements()], &exp_m0)?;
                reference::error(&actual[off_m1..off_m1 + m1.elements()], &exp_m1)?;
                reference::error(&actual[off_aux..off_aux + a_elems], &exp_aux)?;
                reference::error(&actual[off_v0..off_v0 + v0 as usize], &exp_v0)?;
            }
            Ok(())
        })
    }

    fn stats(samples: &mut [f64]) -> (f64, f64, f64) {
        samples.sort_by(f64::total_cmp);
        let n = samples.len();
        let mean = samples.iter().sum::<f64>() / n as f64;
        let median = samples[n / 2];
        let q1 = samples[n / 4];
        let q3 = samples[(3 * n) / 4];
        (mean, median, q3 - q1)
    }

    #[test]
    #[ignore = "pre-warmed steady-state M4 benchmark"]
    fn bench_opt() -> Result<(), String> {
        metal::objc::rc::autoreleasepool(|| {
            let runtime = Runtime::shared()?;
            eprintln!("device={}", runtime.device.name());
            match verify() {
                Ok(v) => eprintln!("verify=OK {v:?}"),
                Err(e) => eprintln!("verify=ERR {e}"),
            }
            let shapes = [
                ("sq_512x512x1", 512, 512, 1),
                ("tall_512x64x5", 512, 64, 5),
                ("tall_2048x24x5", 2048, 24, 5),
                ("wide_512x640x5", 512, 640, 5),
                ("down_256x512x65", 256, 512, 65),
                ("exp_512x512x65", 512, 512, 65),
            ];
            let warmup = 5usize;
            let repeats = 25usize;
            for (tag, rows, cols, batch) in shapes {
                let shape = Shape::new(rows, cols, batch)?;
                let count = shape.elements();
                let weights = runtime.buffer_with(&vec![0x3800u16; count]);
                let fixture: Vec<f32> = (0..count)
                    .map(|i| ((i * 17 + i / 7) % 127) as f32 / 127.0 - 0.5)
                    .collect();
                let gradient = runtime.buffer_with(&fixture);
                let mut optimizer = Muon::new(shape, &weights, 0)?;
                let mut workspace = Workspace::new(shape)?;
                let mut wall_ms = Vec::with_capacity(repeats);
                let mut gpu_ms = Vec::with_capacity(repeats);
                for iter in 0..(warmup + repeats) {
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut(gradient.contents().cast::<f32>(), count)
                    };
                    dst.copy_from_slice(&fixture);
                    let command = runtime.queue.new_command_buffer();
                    let start = Instant::now();
                    optimizer.encode(
                        &mut workspace,
                        command,
                        &weights,
                        0,
                        &gradient,
                        0,
                        Step::muon(),
                    )?;
                    finish(command, format!("bench_opt failed on {tag}"))?;
                    if iter >= warmup {
                        wall_ms.push(start.elapsed().as_secs_f64() * 1000.0);
                        gpu_ms.push(gpu_seconds(command).unwrap_or(0.0) * 1000.0);
                    }
                }
                let (wm, wmed, wiqr) = stats(&mut wall_ms);
                let (gm, gmed, giqr) = stats(&mut gpu_ms);
                // Minimum logical algorithmic bytes for Muon state update (grad R,
                // mom R/W, master R/W, weights W = 22B/elem)
                let state_traffic = count as f64 * 22.0;
                let gb_s = state_traffic / (gmed * 1e-3) / 1e9;
                eprintln!(
                    "MUON {tag:16} wall(ms) mean={wm:7.3} med={wmed:7.3} iqr={wiqr:6.3} | \
                 gpu(ms) mean={gm:7.3} med={gmed:7.3} iqr={giqr:6.3} | ws={}B state_eff={gb_s:6.2}GB/s",
                    workspace.bytes()
                );

                let vs_weights = runtime.buffer_with(&vec![0x3800u16; count]);
                let mut vs_opt = MuonVs::new(shape, &vs_weights, 0)?;
                let mut vs_wall = Vec::with_capacity(repeats);
                let mut vs_gpu = Vec::with_capacity(repeats);
                for iter in 0..(warmup + repeats) {
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut(gradient.contents().cast::<f32>(), count)
                    };
                    dst.copy_from_slice(&fixture);
                    let command = runtime.queue.new_command_buffer();
                    let start = Instant::now();
                    vs_opt.encode(
                        &mut workspace,
                        command,
                        &vs_weights,
                        0,
                        &gradient,
                        0,
                        Step::muon_vs(),
                    )?;
                    finish(command, format!("bench_opt MuonVs failed on {tag}"))?;
                    if iter >= warmup {
                        vs_wall.push(start.elapsed().as_secs_f64() * 1000.0);
                        vs_gpu.push(gpu_seconds(command).unwrap_or(0.0) * 1000.0);
                    }
                }
                let (vwm, vwmed, vwiqr) = stats(&mut vs_wall);
                let (vgm, vgmed, vgiqr) = stats(&mut vs_gpu);
                eprintln!(
                    "MVS  {tag:16} wall(ms) mean={vwm:7.3} med={vwmed:7.3} iqr={vwiqr:6.3} | \
                 gpu(ms) mean={vgm:7.3} med={vgmed:7.3} iqr={vgiqr:6.3} | ratio={:.2}x",
                    vgmed / gmed
                );
            }
            for (tag, count) in [
                ("adam_2560", 2_560u32),
                ("adam_262k", 262_144u32),
                ("adam_16m", 16_777_216u32),
            ] {
                let weights = runtime.buffer_with(&vec![0x3800u16; count as usize]);
                let fixture: Vec<f32> = (0..count as usize)
                    .map(|i| ((i * 17 + i / 7) % 127) as f32 / 127.0 - 0.5)
                    .collect();
                let gradient = runtime.buffer_with(&fixture);
                let mut optimizer = Adam::new(&weights, 0, count)?;
                let mut wall_ms = Vec::with_capacity(repeats);
                let mut gpu_ms = Vec::with_capacity(repeats);
                for iter in 0..(warmup + repeats) {
                    let command = runtime.queue.new_command_buffer();
                    let start = Instant::now();
                    optimizer.encode(command, &weights, 0, &gradient, 0, Step::adamw())?;
                    finish(command, format!("bench_opt failed on {tag}"))?;
                    if iter >= warmup {
                        wall_ms.push(start.elapsed().as_secs_f64() * 1000.0);
                        gpu_ms.push(gpu_seconds(command).unwrap_or(0.0) * 1000.0);
                    }
                }
                let (wm, wmed, wiqr) = stats(&mut wall_ms);
                let (gm, gmed, giqr) = stats(&mut gpu_ms);
                // Exact AdamW memory traffic per element: grad R(4) + m R/W(8) + v
                // R/W(8) + master R/W(8) + w W(2) = 30 B/elem
                let bytes = count as f64 * 30.0;
                let gb_s = bytes / (gmed * 1e-3) / 1e9;
                eprintln!(
                    "ADAM {tag:16} wall(ms) mean={wm:7.3} med={wmed:7.3} iqr={wiqr:6.3} | \
                 gpu(ms) mean={gm:7.3} med={gmed:7.3} iqr={giqr:6.3} | bw={gb_s:6.2}GB/s"
                );
            }
            Ok(())
        })
    }
}
