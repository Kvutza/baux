//! Cross-backend parity tests for Lean 4 `TensorIr`-generated kernels:
//! verifies Lean `evalFloat` golden == emitted `#![no_std]` Rust slice code ==
//! emitted StableHLO on TVM (`TvmExecutable`) == emitted StableHLO on IREE
//! (`llvm-cpu` and `metal-spirv` when `BAUX_IREE_COMPILE` is provided).

use std::path::Path;
use std::process::Command;

use super::{Executable, Tensor, TvmExecutable, TvmTensor};
use baux_semantics::optimizer::lean_kernels::{
    AXPBY_DST, AXPBY_HLO, AXPBY_SCRATCH, CONE_HIGH, CONE_HLO, CONE_LOW, CONE_SCRATCH, DIAGINV_EMA,
    DIAGINV_HLO, DIAGINV_INV, DIAGINV_SCRATCH, KACZ_HLO, KACZ_RAD, KACZ_SCRATCH, KACZ_STEP,
    KRON_GRAD, KRON_HLO, KRON_PREC, KRON_SCRATCH, LSE_HLO, LSE_MAX, LSE_OUT, LSE_SCRATCH,
    POLYA_HLO, POLYA_MSG, POLYA_SCRATCH, POLYA_WEIGHT, PRECEMA_HLO, PRECEMA_OUT, PRECEMA_SCRATCH,
    PolyaIn, axpby, cone, diaginv, kacz, kron, lse, polya, precema,
};

fn to_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|x| x.to_ne_bytes()).collect()
}

fn from_bytes(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|chunk| f32::from_ne_bytes(chunk.try_into().unwrap()))
        .collect()
}

fn assert_close(label: &str, actual: &[f32], expected: &[f32], tol: f32) {
    assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
    for (idx, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        let diff = (a - e).abs();
        assert!(
            diff <= tol,
            "{label}[{idx}]: actual={a} expected={e} diff={diff} > {tol}"
        );
    }
}

fn run_tvm(hlo: &str, inputs: &[(&[usize], &[f32])]) -> Option<Vec<Vec<f32>>> {
    let importer = std::env::var_os("BAUX_MLIR_IMPORTER")?;
    let exe = TvmExecutable::compile(hlo, "main", Path::new(&importer)).unwrap();
    let tensors: Vec<TvmTensor> = inputs
        .iter()
        .map(|(shape, vals)| {
            TvmTensor::put(
                Tensor::new(shape.to_vec(), "float32").unwrap(),
                &to_bytes(vals),
            )
            .unwrap()
        })
        .collect();
    let refs: Vec<&TvmTensor> = tensors.iter().collect();
    let outputs = exe.run(&refs).unwrap();
    Some(
        outputs
            .iter()
            .map(|t| from_bytes(&t.read().unwrap()))
            .collect(),
    )
}

fn run_iree(
    name: &str,
    hlo: &str,
    device: &str,
    backend: &str,
    inputs: &[(&[usize], &[f32])],
    out_shapes: &[&[usize]],
) -> Option<Vec<Vec<f32>>> {
    let compiler = std::env::var_os("BAUX_IREE_COMPILE")?;
    let compiler = Path::new(&compiler);
    let tmp = tempfile::tempdir().unwrap();
    let mlir_path = tmp.path().join(format!("{name}.mlir"));
    let vmfb_path = tmp.path().join(format!("{name}-{device}.vmfb"));
    std::fs::write(&mlir_path, hlo).unwrap();

    let tool = tmp.path().join("iree-compile");
    let lib = tmp.path().join("libIREECompiler.dylib");
    std::fs::copy(compiler, &tool).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mut perms = std::fs::metadata(&tool).unwrap().permissions();
        perms.set_mode(0o755);
        std::fs::set_permissions(&tool, perms).unwrap();
        let src_lib = compiler.parent().unwrap().join("libIREECompiler.dylib");
        std::os::unix::fs::symlink(src_lib, &lib).unwrap();
    }

    let status = Command::new(&tool)
        .args([
            mlir_path.to_str().unwrap(),
            "-o",
            vmfb_path.to_str().unwrap(),
            "--iree-input-type=stablehlo",
            &format!("--iree-hal-target-backends={backend}"),
            "--iree-metal-compile-to-metallib=false",
            "--iree-input-demote-f64-to-f32=false",
            "--iree-input-demote-f32-to-f16=false",
            "--iree-input-demote-i64-to-i32=false",
            "--iree-input-promote-bf16-to-f32=false",
            "--iree-input-promote-f16-to-f32=false",
        ])
        .status()
        .unwrap();
    assert!(
        status.success(),
        "iree-compile failed for {name} on {backend}"
    );

    let bytecode = std::fs::read(&vmfb_path).unwrap();
    let in_specs: Vec<Tensor> = inputs
        .iter()
        .map(|(s, _)| Tensor::new(s.to_vec(), "float32").unwrap())
        .collect();
    let out_specs: Vec<Tensor> = out_shapes
        .iter()
        .map(|s| Tensor::new(s.to_vec(), "float32").unwrap())
        .collect();
    let exe = Executable::load(
        &bytecode,
        &format!("{name}.main"),
        device,
        in_specs.clone(),
        out_specs,
    )
    .unwrap();
    let bufs: Vec<_> = in_specs
        .into_iter()
        .zip(inputs.iter())
        .map(|(spec, (_, vals))| exe.put(spec, &to_bytes(vals)).unwrap())
        .collect();
    let outs = exe.run(&bufs).unwrap();
    Some(
        outs.iter()
            .map(|b| from_bytes(&b.read().unwrap()))
            .collect(),
    )
}

#[test]
fn kacz_parity() {
    let y = [2.5_f32, 0.2, -3.0, 1.0];
    let pred = [1.0_f32, 0.0, -1.0, 1.2];
    let eta = [0.5_f32; 4];
    let diag = [1.0_f32, 1.0, 2.0, 1.0];
    let rad_sq = [4.0_f32; 4];

    let mut step = [0.0_f32; 4];
    let mut next_rad = [0.0_f32; 4];
    let mut scratch = [0.0_f32; KACZ_SCRATCH];
    kacz(
        4,
        &y,
        &pred,
        &eta,
        &diag,
        &rad_sq,
        &mut step,
        &mut next_rad,
        &mut scratch,
    );
    assert_close("rust kacz step", &step, KACZ_STEP, 1e-6);
    assert_close("rust kacz rad", &next_rad, KACZ_RAD, 1e-6);

    let inputs: &[(&[usize], &[f32])] = &[
        (&[4], &y),
        (&[4], &pred),
        (&[4], &eta),
        (&[4], &diag),
        (&[4], &rad_sq),
    ];
    if let Some(outs) = run_tvm(KACZ_HLO, inputs) {
        assert_close("tvm kacz step", &outs[0], KACZ_STEP, 1e-6);
        assert_close("tvm kacz rad", &outs[1], KACZ_RAD, 1e-6);
    }
    for (dev, be) in [("cpu", "llvm-cpu"), ("metal", "metal-spirv")] {
        if let Some(outs) = run_iree("kacz", KACZ_HLO, dev, be, inputs, &[&[4], &[4]]) {
            assert_close(&format!("iree-{dev} kacz step"), &outs[0], KACZ_STEP, 1e-6);
            assert_close(&format!("iree-{dev} kacz rad"), &outs[1], KACZ_RAD, 1e-6);
        }
    }
}

#[test]
fn cone_parity() {
    let anchor_y = [
        1.0_f32, 1.4, 0.8, 1.2, 2.0, 2.5, 1.9, 2.1, -0.5, -0.2, -0.8, -0.4,
    ];
    let cand_pred = [1.5_f32, 2.3, -0.3];
    let anchor_pred = [
        1.1_f32, 1.3, 0.9, 1.0, 1.9, 2.4, 1.8, 2.0, -0.4, -0.3, -0.7, -0.5,
    ];
    let kern_dist = [
        0.2_f32, 0.5, 0.4, 0.3, 0.1, 0.6, 0.3, 0.2, 0.4, 0.2, 0.5, 0.3,
    ];
    let rad = [
        0.8_f32, 0.8, 0.8, 0.8, 0.5, 0.5, 0.5, 0.5, 1.0, 1.0, 1.0, 1.0,
    ];
    let noise = [0.1_f32; 12];

    let mut low = [0.0_f32; 3];
    let mut high = [0.0_f32; 3];
    let mut scratch = [0.0_f32; CONE_SCRATCH];
    cone(
        3,
        4,
        &anchor_y,
        &cand_pred,
        &anchor_pred,
        &kern_dist,
        &rad,
        &noise,
        &mut low,
        &mut high,
        &mut scratch,
    );
    assert_close("rust cone low", &low, CONE_LOW, 1e-5);
    assert_close("rust cone high", &high, CONE_HIGH, 1e-5);

    let inputs: &[(&[usize], &[f32])] = &[
        (&[3, 4], &anchor_y),
        (&[3], &cand_pred),
        (&[3, 4], &anchor_pred),
        (&[3, 4], &kern_dist),
        (&[3, 4], &rad),
        (&[3, 4], &noise),
    ];
    if let Some(outs) = run_tvm(CONE_HLO, inputs) {
        assert_close("tvm cone low", &outs[0], CONE_LOW, 1e-5);
        assert_close("tvm cone high", &outs[1], CONE_HIGH, 1e-5);
    }
    for (dev, be) in [("cpu", "llvm-cpu"), ("metal", "metal-spirv")] {
        if let Some(outs) = run_iree("cone", CONE_HLO, dev, be, inputs, &[&[3], &[3]]) {
            assert_close(&format!("iree-{dev} cone low"), &outs[0], CONE_LOW, 1e-5);
            assert_close(&format!("iree-{dev} cone high"), &outs[1], CONE_HIGH, 1e-5);
        }
    }
}

#[test]
fn kron_parity() {
    let prior_s = [
        1.0_f32, 0.1, 0.0, 0.0, 0.1, 1.0, 0.1, 0.0, 0.0, 0.1, 1.0, 0.1, 0.0, 0.0, 0.1, 1.0,
    ];
    let act_x = [
        0.5_f32, -0.2, 0.3, 0.1, -0.4, -0.1, 0.6, 0.2, -0.3, 0.5, 0.4, 0.1, -0.5, 0.2, 0.3, -0.2,
        0.3, 0.1, 0.4, -0.1,
    ];
    let res_r = [
        0.2_f32, -0.1, 0.4, 0.3, -0.2, -0.3, 0.5, -0.1, 0.2, 0.1, 0.1, 0.2, 0.3, -0.4, 0.5,
    ];
    let eye = [
        1.0_f32, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
    ];
    let rho = [0.9_f32];
    let lam = [0.05_f32];

    let mut prec = [0.0_f32; 16];
    let mut grad = [0.0_f32; 12];
    let mut scratch = [0.0_f32; KRON_SCRATCH];
    kron(
        4,
        3,
        5,
        &prior_s,
        &act_x,
        &res_r,
        &eye,
        &rho,
        &lam,
        &mut prec,
        &mut grad,
        &mut scratch,
    );
    assert_close("rust kron prec", &prec, KRON_PREC, 1e-5);
    assert_close("rust kron grad", &grad, KRON_GRAD, 1e-5);

    let inputs: &[(&[usize], &[f32])] = &[
        (&[4, 4], &prior_s),
        (&[4, 5], &act_x),
        (&[3, 5], &res_r),
        (&[4, 4], &eye),
        (&[], &rho),
        (&[], &lam),
    ];
    if let Some(outs) = run_tvm(KRON_HLO, inputs) {
        assert_close("tvm kron prec", &outs[0], KRON_PREC, 1e-5);
        assert_close("tvm kron grad", &outs[1], KRON_GRAD, 1e-5);
    }
    for (dev, be) in [("cpu", "llvm-cpu"), ("metal", "metal-spirv")] {
        if let Some(outs) = run_iree("kron", KRON_HLO, dev, be, inputs, &[&[4, 4], &[3, 4]]) {
            assert_close(&format!("iree-{dev} kron prec"), &outs[0], KRON_PREC, 1e-5);
            assert_close(&format!("iree-{dev} kron grad"), &outs[1], KRON_GRAD, 1e-5);
        }
    }
}

#[test]
fn precema_parity() {
    let batch_p = [1.25_f32, 0.5, 2.0, 0.75];
    let ema_in = [0.8_f32, 1.2, 0.4, 1.6];
    let beta = [0.9_f32];

    let mut ema_out = [0.0_f32; 4];
    let mut scratch = [0.0_f32; PRECEMA_SCRATCH];
    precema(4, &batch_p, &ema_in, &beta, &mut ema_out, &mut scratch);
    assert_close("rust precema out", &ema_out, PRECEMA_OUT, 1e-5);

    let inputs: &[(&[usize], &[f32])] = &[(&[4], &batch_p), (&[4], &ema_in), (&[], &beta)];
    let mut backends = 2usize;
    if let Some(outs) = run_tvm(PRECEMA_HLO, inputs) {
        assert_close("tvm precema out", &outs[0], PRECEMA_OUT, 1e-5);
        backends += 1;
    }
    for (dev, be) in [("cpu", "llvm-cpu"), ("metal", "metal-spirv")] {
        if let Some(outs) = run_iree("precema", PRECEMA_HLO, dev, be, inputs, &[&[4]]) {
            assert_close(
                &format!("iree-{dev} precema out"),
                &outs[0],
                PRECEMA_OUT,
                1e-5,
            );
            backends += 1;
        }
    }
    println!("precema_parity: verified {backends}/5 backends");
}

#[test]
fn diaginv_parity() {
    let batch_d = [2.0_f32, 0.5, 1.5, 0.0, 0.4, -0.2, 1.2, 0.8];
    let ema_in = [1.0_f32, 1.0, 0.5, 0.5, 0.2, -0.1, 0.6, 0.4];
    let beta = [0.75_f32];
    let ridge = [0.1_f32];
    let floor = [1.0e-12_f32];

    let mut ema_out = [0.0_f32; 8];
    let mut inv_out = [0.0_f32; 8];
    let mut scratch = [0.0_f32; DIAGINV_SCRATCH];
    diaginv(
        2,
        4,
        &batch_d,
        &ema_in,
        &beta,
        &ridge,
        &floor,
        &mut ema_out,
        &mut inv_out,
        &mut scratch,
    );
    assert_close("rust diaginv ema", &ema_out, DIAGINV_EMA, 1e-5);
    assert_close("rust diaginv inv", &inv_out, DIAGINV_INV, 1e-5);

    let inputs: &[(&[usize], &[f32])] = &[
        (&[2, 4], &batch_d),
        (&[2, 4], &ema_in),
        (&[], &beta),
        (&[], &ridge),
        (&[], &floor),
    ];
    let mut backends = 2usize;
    if let Some(outs) = run_tvm(DIAGINV_HLO, inputs) {
        assert_close("tvm diaginv ema", &outs[0], DIAGINV_EMA, 1e-5);
        assert_close("tvm diaginv inv", &outs[1], DIAGINV_INV, 1e-5);
        backends += 1;
    }
    for (dev, be) in [("cpu", "llvm-cpu"), ("metal", "metal-spirv")] {
        if let Some(outs) = run_iree("diaginv", DIAGINV_HLO, dev, be, inputs, &[&[2, 4], &[2, 4]]) {
            assert_close(
                &format!("iree-{dev} diaginv ema"),
                &outs[0],
                DIAGINV_EMA,
                1e-5,
            );
            assert_close(
                &format!("iree-{dev} diaginv inv"),
                &outs[1],
                DIAGINV_INV,
                1e-5,
            );
            backends += 1;
        }
    }
    println!("diaginv_parity: verified {backends}/5 backends");
}

#[test]
fn polya_parity() {
    let master_in = [
        0.5_f32, -0.25, 1.0, 0.1, -0.4, 0.8, 0.0, -0.6, 0.3, 0.2, -0.5, 0.75,
    ];
    let msg_in = [
        0.1_f32, -0.2, 0.3, -0.1, 0.0, 0.5, -0.4, 0.2, -0.3, 0.1, 0.4, -0.5,
    ];
    let grad = [
        2.0_f32, -1.5, 12.0, 0.5, -8.0, 1.0, 0.25, -3.0, 0.75, -0.5, 6.0, -10.0,
    ];
    let prec_ema = [0.2_f32, 0.5, 0.1, 0.4];
    let scale = [0.5_f32];
    let beta = [0.8_f32];
    let ridge = [0.05_f32];
    let rate = [0.01_f32];
    let decay = [0.1_f32];

    let mut msg_out = [0.0_f32; 12];
    let mut master_out = [0.0_f32; 12];
    let mut scratch = [0.0_f32; POLYA_SCRATCH];
    polya(
        3,
        4,
        &PolyaIn {
            master_in: &master_in,
            msg_in: &msg_in,
            grad: &grad,
            prec_ema: &prec_ema,
            scale: &scale,
            beta: &beta,
            ridge: &ridge,
            rate: &rate,
            decay: &decay,
        },
        &mut msg_out,
        &mut master_out,
        &mut scratch,
    );
    assert_close("rust polya msg", &msg_out, POLYA_MSG, 1e-5);
    assert_close("rust polya weight", &master_out, POLYA_WEIGHT, 1e-5);

    let inputs: &[(&[usize], &[f32])] = &[
        (&[3, 4], &master_in),
        (&[3, 4], &msg_in),
        (&[3, 4], &grad),
        (&[4], &prec_ema),
        (&[], &scale),
        (&[], &beta),
        (&[], &ridge),
        (&[], &rate),
        (&[], &decay),
    ];
    let mut backends = 2usize;
    if let Some(outs) = run_tvm(POLYA_HLO, inputs) {
        assert_close("tvm polya msg", &outs[0], POLYA_MSG, 1e-5);
        assert_close("tvm polya weight", &outs[1], POLYA_WEIGHT, 1e-5);
        backends += 1;
    }
    for (dev, be) in [("cpu", "llvm-cpu"), ("metal", "metal-spirv")] {
        if let Some(outs) = run_iree("polya", POLYA_HLO, dev, be, inputs, &[&[3, 4], &[3, 4]]) {
            assert_close(&format!("iree-{dev} polya msg"), &outs[0], POLYA_MSG, 1e-5);
            assert_close(
                &format!("iree-{dev} polya weight"),
                &outs[1],
                POLYA_WEIGHT,
                1e-5,
            );
            backends += 1;
        }
    }
    println!("polya_parity: verified {backends}/5 backends");
}

#[test]
fn axpby_parity() {
    let x = [
        1.0_f32, -2.0, 0.5, 3.0, 0.25, -1.0, 2.0, 0.0, 1.5, -0.5, 4.0, 0.75,
    ];
    let y = [
        0.5_f32, 1.0, -1.5, 0.25, 2.0, 0.0, -0.75, 1.25, -2.0, 3.0, 0.5, -1.0,
    ];
    let alpha = [1.5_f32];
    let beta = [-0.5_f32];
    let diag = [0.25_f32];

    let mut dst = [0.0_f32; 12];
    let mut scratch = [0.0_f32; AXPBY_SCRATCH];
    axpby(3, 4, &x, &y, &alpha, &beta, &diag, &mut dst, &mut scratch);
    assert_close("rust axpby dst", &dst, AXPBY_DST, 1e-5);

    let inputs: &[(&[usize], &[f32])] = &[
        (&[3, 4], &x),
        (&[3, 4], &y),
        (&[], &alpha),
        (&[], &beta),
        (&[], &diag),
    ];
    let mut backends = 2usize;
    if let Some(outs) = run_tvm(AXPBY_HLO, inputs) {
        assert_close("tvm axpby dst", &outs[0], AXPBY_DST, 1e-5);
        backends += 1;
    }
    for (dev, be) in [("cpu", "llvm-cpu"), ("metal", "metal-spirv")] {
        if let Some(outs) = run_iree("axpby", AXPBY_HLO, dev, be, inputs, &[&[3, 4]]) {
            assert_close(&format!("iree-{dev} axpby dst"), &outs[0], AXPBY_DST, 1e-5);
            backends += 1;
        }
    }
    println!("axpby_parity: verified {backends}/5 backends (rust+golden always)");
}

#[test]
fn lse_parity() {
    let x = [
        1.0_f32, 2.0, -1.0, 0.5, 0.0, -0.5, 3.0, 1.5, -2.0, 0.25, 0.75, -1.5,
    ];

    let mut rowmax = [0.0_f32; 3];
    let mut lse_out = [0.0_f32; 3];
    let mut scratch = [0.0_f32; LSE_SCRATCH];
    lse(3, 4, &x, &mut rowmax, &mut lse_out, &mut scratch);
    assert_close("rust lse max", &rowmax, LSE_MAX, 1e-5);
    assert_close("rust lse out", &lse_out, LSE_OUT, 1e-5);

    let inputs: &[(&[usize], &[f32])] = &[(&[3, 4], &x)];
    let mut backends = 2usize;
    if let Some(outs) = run_tvm(LSE_HLO, inputs) {
        assert_close("tvm lse max", &outs[0], LSE_MAX, 1e-5);
        assert_close("tvm lse out", &outs[1], LSE_OUT, 1e-5);
        backends += 1;
    }
    for (dev, be) in [("cpu", "llvm-cpu"), ("metal", "metal-spirv")] {
        if let Some(outs) = run_iree("lse", LSE_HLO, dev, be, inputs, &[&[3], &[3]]) {
            assert_close(&format!("iree-{dev} lse max"), &outs[0], LSE_MAX, 1e-5);
            assert_close(&format!("iree-{dev} lse out"), &outs[1], LSE_OUT, 1e-5);
            backends += 1;
        }
    }
    println!("lse_parity: verified {backends}/5 backends (rust+golden always)");
}
