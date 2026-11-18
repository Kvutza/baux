use baux::artifact::json::{Value, json};
use baux_cuda_device::{MatmulShape, fbt_model};
use cuda_core::{CudaContext, CudaStream, DeviceBuffer, simt::LaunchConfig2D};
use half::f16;

use super::{matmul, matmul_f16};
use crate::capture::{CudaResult, cuda_error, load_model, read_prefix, target_name, timing_event};

fn sample_value(index: usize, salt: usize) -> f32 {
    let raw = (((index * 37 + salt * 17) % 127) as f32 / 64.0) - 0.984375;
    f16::from_f32(raw).to_f32()
}

fn check_tf32(
    module: &fbt_model::LoadedModule,
    stream: &CudaStream,
    rows: usize,
    cols: usize,
    inner: usize,
    continuous: bool,
) -> CudaResult<f32> {
    let make = |i: usize, salt: usize| {
        if continuous {
            (((i * 37 + salt * 17) % 1009) as f32 / 503.0) - 1.0
        } else {
            sample_value(i, salt)
        }
    };
    let a: Vec<f32> = (0..rows * inner).map(|i| make(i, 3)).collect();
    let b: Vec<f32> = (0..inner * cols).map(|i| make(i, 11)).collect();
    let a_dev = DeviceBuffer::from_host(stream, &a).map_err(cuda_error)?;
    let b_dev = DeviceBuffer::from_host(stream, &b).map_err(cuda_error)?;
    let mut out_dev = DeviceBuffer::<f32>::zeroed(stream, rows * cols).map_err(cuda_error)?;
    matmul(
        module,
        stream,
        &a_dev,
        &b_dev,
        &mut out_dev,
        rows,
        cols,
        inner,
    )?;
    let actual = read_prefix(&out_dev, stream, rows * cols)?;
    let mut max_err = 0.0_f32;
    for r in 0..rows {
        for c in 0..cols {
            let mut sum = 0.0_f64;
            let mut abs_sum = 0.0_f64;
            for k in 0..inner {
                let av = f64::from(a[r * inner + k]);
                let bv = f64::from(b[k * cols + c]);
                sum += av * bv;
                abs_sum += (av * bv).abs();
            }
            let got = actual[r * cols + c];
            let err = (got as f64 - sum).abs() as f32;
            let bound = if continuous {
                1.0e-4 + (abs_sum as f32) * 1.5e-3
            } else {
                1.0e-4 + (sum.abs() as f32) * 1.0e-3
            };
            if !got.is_finite() || err > bound {
                return Err(format!(
                    "TF32 GEMM mismatch ({rows}x{cols}x{inner}, cont={continuous}) at ({r},{c}): got {got} expected {sum}"
                ));
            }
            max_err = max_err.max(err);
        }
    }
    Ok(max_err)
}

fn check_f16(
    module: &fbt_model::LoadedModule,
    stream: &CudaStream,
    rows: usize,
    cols: usize,
    inner: usize,
    scale: f32,
) -> CudaResult<f32> {
    let a: Vec<u16> = (0..rows * inner)
        .map(|i| f16::from_f32(sample_value(i, 5)).to_bits())
        .collect();
    let bt: Vec<u16> = (0..cols * inner)
        .map(|i| f16::from_f32(sample_value(i, 13)).to_bits())
        .collect();
    let a_dev = DeviceBuffer::from_host(stream, &a).map_err(cuda_error)?;
    let b_dev = DeviceBuffer::from_host(stream, &bt).map_err(cuda_error)?;
    let mut out_dev = DeviceBuffer::<f32>::zeroed(stream, rows * cols).map_err(cuda_error)?;
    matmul_f16(
        module,
        stream,
        &a_dev,
        &b_dev,
        &mut out_dev,
        rows,
        cols,
        inner,
        scale,
    )?;
    let actual = read_prefix(&out_dev, stream, rows * cols)?;
    let mut max_err = 0.0_f32;
    for r in 0..rows {
        for c in 0..cols {
            let mut sum = 0.0_f64;
            for k in 0..inner {
                let av = f64::from(f16::from_bits(a[r * inner + k]).to_f32());
                let bv = f64::from(f16::from_bits(bt[c * inner + k]).to_f32());
                sum += av * bv;
            }
            let expected = sum * f64::from(scale);
            let got = actual[r * cols + c];
            let err = (got as f64 - expected).abs() as f32;
            let bound = 1.0e-4 + (expected.abs() as f32) * 5.0e-4;
            if !got.is_finite() || err > bound {
                return Err(format!(
                    "FP16 GEMM mismatch ({rows}x{cols}x{inner}) at ({r},{c}): got {got} expected {expected}"
                ));
            }
            max_err = max_err.max(err);
        }
    }
    Ok(max_err)
}

/// Verify both `matmul_turing` (TF32 Tensor Core + `cp.async`) and `matmul_f16`
/// (FP16 Tensor Core + `ldmatrix` + `cp.async` + register epilogue) across
/// aligned and unaligned tail dimensions against FP64 reference.
pub fn parity() -> CudaResult<()> {
    let context = CudaContext::new(0).map_err(cuda_error)?;
    let stream = context.default_stream();
    let module = load_model(&context)?;
    let mut max_tf32_exact = 0.0_f32;
    let mut max_tf32_cont = 0.0_f32;
    let mut max_f16 = 0.0_f32;
    for (rows, cols, inner) in [
        (3, 5, 7),
        (17, 29, 37),
        (64, 16, 32),
        (65, 33, 49),
        (128, 64, 64),
    ] {
        max_tf32_exact =
            max_tf32_exact.max(check_tf32(&module, &stream, rows, cols, inner, false)?);
        max_tf32_cont = max_tf32_cont.max(check_tf32(&module, &stream, rows, cols, inner, true)?);
        max_f16 = max_f16.max(check_f16(&module, &stream, rows, cols, inner, 0.75)?);
    }
    let a128 = DeviceBuffer::from_host(&stream, &vec![0.25f32; 256 * 64]).map_err(cuda_error)?;
    let b128 = DeviceBuffer::from_host(&stream, &vec![0.5f32; 64 * 128]).map_err(cuda_error)?;
    let mut c128 = DeviceBuffer::<f32>::zeroed(&stream, 256 * 128).map_err(cuda_error)?;
    super::matmul_wide(&module, &stream, &a128, &b128, &mut c128, 256, 128, 64, 128)?;
    let out128 = crate::capture::read_prefix(&c128, &stream, 256 * 128)?;
    let err128 = out128
        .iter()
        .map(|&v| (v - 8.0).abs())
        .fold(0.0f32, f32::max);
    if err128 > 1.0e-3 {
        return Err(format!("matmul_turing128 parity failed: max_err={err128}"));
    }
    context.check_err().map_err(cuda_error)?;
    let target = target_name(&context)?;
    println!(
        "GEMM_PARITY ok=true target={target} max_tf32_exact_err={max_tf32_exact:.6e} \
         max_tf32_cont_err={max_tf32_cont:.6e} max_f16_err={max_f16:.6e}"
    );
    Ok(())
}

fn stats(mut times: Vec<f32>, flops: f64) -> Value {
    times.sort_by(f32::total_cmp);
    let n = times.len();
    let median = times[n / 2];
    let q1 = times[n / 4];
    let q3 = times[(3 * n) / 4];
    let mean = times.iter().copied().sum::<f32>() / n as f32;
    let tflops = flops / (f64::from(median) * 1.0e9);
    json!({
        "median_ms": median,
        "mean_ms": mean,
        "iqr_ms": q3 - q1,
        "tflops": tflops,
    })
}

fn time_kernel(
    stream: &CudaStream,
    warmup: usize,
    measured: usize,
    mut run: impl FnMut() -> CudaResult<()>,
) -> CudaResult<Vec<f32>> {
    for _ in 0..warmup {
        run()?;
    }
    stream.synchronize().map_err(cuda_error)?;
    let mut samples = Vec::with_capacity(measured);
    for _ in 0..measured {
        let start = timing_event(stream)?;
        run()?;
        let end = timing_event(stream)?;
        stream.synchronize().map_err(cuda_error)?;
        samples.push(start.elapsed_ms(&end).map_err(cuda_error)?);
    }
    Ok(samples)
}

fn run_scalar_ref(
    module: &fbt_model::LoadedModule,
    stream: &CudaStream,
    a: &DeviceBuffer<f32>,
    b: &DeviceBuffer<f32>,
    out: &mut DeviceBuffer<f32>,
    rows: usize,
    cols: usize,
    inner: usize,
) -> CudaResult<()> {
    let shape = MatmulShape {
        rows: rows as u32,
        columns: cols as u32,
        inner: inner as u32,
        input_stride: inner as u32,
        weight_stride: cols as u32,
        output_stride: cols as u32,
        input_offset: 0,
        weight_offset: 0,
        output_offset: 0,
    };
    let launch = module
        .prepare_matmul(LaunchConfig2D::new(
            (cols.div_ceil(16) as u32, rows.div_ceil(16) as u32),
            (16, 16),
            0,
        ))
        .map_err(cuda_error)?;
    module
        .matmul(
            stream,
            &launch,
            a,
            b,
            cuda_host::RowWidth::new(out, cols as u32),
            shape,
        )
        .map_err(cuda_error)
}

/// Pre-warmed steady-state GEMM benchmark across real FBT projection shapes.
pub fn measure() -> CudaResult<Value> {
    const WARMUP: usize = 5;
    const MEASURED: usize = 20;
    parity()?;
    let context = CudaContext::new(0).map_err(cuda_error)?;
    let stream = context.default_stream();
    let module = load_model(&context)?;
    let mut records = Vec::new();
    for (rows, cols, inner) in [
        (4096usize, 640usize, 512usize),
        (4096, 512, 512),
        (4096, 128, 512),
        (4096, 2048, 2048),
    ] {
        let a_f32: Vec<f32> = (0..rows * inner).map(|i| sample_value(i, 1)).collect();
        let b_f32: Vec<f32> = (0..inner * cols).map(|i| sample_value(i, 2)).collect();
        let a_u16: Vec<u16> = a_f32.iter().map(|&v| f16::from_f32(v).to_bits()).collect();
        let b_u16: Vec<u16> = b_f32.iter().map(|&v| f16::from_f32(v).to_bits()).collect();
        let a_dev = DeviceBuffer::from_host(&stream, &a_f32).map_err(cuda_error)?;
        let b_dev = DeviceBuffer::from_host(&stream, &b_f32).map_err(cuda_error)?;
        let ah_dev = DeviceBuffer::from_host(&stream, &a_u16).map_err(cuda_error)?;
        let bh_dev = DeviceBuffer::from_host(&stream, &b_u16).map_err(cuda_error)?;
        let mut out_dev = DeviceBuffer::<f32>::zeroed(&stream, rows * cols).map_err(cuda_error)?;
        let flops = 2.0 * rows as f64 * cols as f64 * inner as f64;
        let scalar = time_kernel(&stream, WARMUP, MEASURED, || {
            run_scalar_ref(
                &module,
                &stream,
                &a_dev,
                &b_dev,
                &mut out_dev,
                rows,
                cols,
                inner,
            )
        })?;
        let tf32 = time_kernel(&stream, WARMUP, MEASURED, || {
            matmul(
                &module,
                &stream,
                &a_dev,
                &b_dev,
                &mut out_dev,
                rows,
                cols,
                inner,
            )
        })?;
        let fp16 = time_kernel(&stream, WARMUP, MEASURED, || {
            matmul_f16(
                &module,
                &stream,
                &ah_dev,
                &bh_dev,
                &mut out_dev,
                rows,
                cols,
                inner,
                1.0,
            )
        })?;
        records.push(json!({
            "rows": rows,
            "cols": cols,
            "inner": inner,
            "scalar_f32": stats(scalar, flops),
            "tensor_tf32": stats(tf32, flops),
            "tensor_f16": stats(fp16, flops),
        }));
    }
    Ok(json!({
        "schema": "baux.gemm-kernels.v1",
        "hardware": context.device_name().map_err(cuda_error)?,
        "target": target_name(&context)?,
        "warmup": WARMUP,
        "measured": MEASURED,
        "records": records,
    }))
}
