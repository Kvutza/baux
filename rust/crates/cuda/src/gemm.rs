//! Tensor-core GEMM dispatch (`sm_80` TF32 `mma.sync.m16n8k8` & FP16
//! `mma.sync.m16n8k16` with `cp.async` double-buffering) through the compiled
//! CUDA-Oxide device module.
use crate::capture::{CudaResult, cuda_error};
use baux_cuda_device::{MatmulShape, fbt_model};
use cuda_core::{CudaStream, DeviceBuffer, simt::LaunchConfig2D};

mod verify;

pub use verify::{measure, parity};

pub(crate) fn matmul(
    module: &fbt_model::LoadedModule,
    stream: &CudaStream,
    input: &DeviceBuffer<f32>,
    weights: &DeviceBuffer<f32>,
    output: &mut DeviceBuffer<f32>,
    rows: usize,
    columns: usize,
    inner: usize,
) -> CudaResult<()> {
    matmul_at(
        module, stream, input, weights, output, rows, columns, inner, 0,
    )
}

pub(crate) fn matmul_at(
    module: &fbt_model::LoadedModule,
    stream: &CudaStream,
    input: &DeviceBuffer<f32>,
    weights: &DeviceBuffer<f32>,
    output: &mut DeviceBuffer<f32>,
    rows: usize,
    columns: usize,
    inner: usize,
    first: usize,
) -> CudaResult<()> {
    matmul_slice(
        module, stream, input, weights, output, rows, columns, inner, first, 0,
    )
}

#[allow(clippy::too_many_arguments)]
fn matmul_slice(
    module: &fbt_model::LoadedModule,
    stream: &CudaStream,
    input: &DeviceBuffer<f32>,
    weights: &DeviceBuffer<f32>,
    output: &mut DeviceBuffer<f32>,
    rows: usize,
    columns: usize,
    inner: usize,
    first: usize,
    weight_offset: usize,
) -> CudaResult<()> {
    if first
        .checked_add(rows)
        .and_then(|v| v.checked_mul(inner))
        .is_none_or(|v| v > input.len())
        || weight_offset
            .checked_add(inner * columns)
            .is_none_or(|v| v > weights.len())
    {
        return Err("matmul input/weight range exceeds allocation".into());
    }
    let shape = MatmulShape {
        rows: rows as u32,
        columns: columns as u32,
        inner: inner as u32,
        input_stride: inner as u32,
        weight_stride: columns as u32,
        output_stride: columns as u32,
        input_offset: (first * inner) as u64,
        weight_offset: weight_offset as u64,
        output_offset: 0,
    };
    if rows >= 256 && columns >= 64 {
        let launch = module
            .prepare_matmul_turing128(LaunchConfig2D::new(
                (columns.div_ceil(64) as u32, rows.div_ceil(128) as u32),
                (256, 1),
                0,
            ))
            .map_err(cuda_error)?;
        return module
            .matmul_turing128(
                stream,
                &launch,
                input,
                weights,
                cuda_host::RowWidth::new(output, columns as u32),
                shape,
            )
            .map_err(cuda_error);
    }
    let launch = module
        .prepare_matmul_turing(LaunchConfig2D::new(
            (columns.div_ceil(64) as u32, rows.div_ceil(64) as u32),
            (256, 1),
            0,
        ))
        .map_err(cuda_error)?;
    module
        .matmul_turing(
            stream,
            &launch,
            input,
            weights,
            cuda_host::RowWidth::new(output, columns as u32),
            shape,
        )
        .map_err(cuda_error)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn matmul_wide(
    module: &fbt_model::LoadedModule,
    stream: &CudaStream,
    input: &DeviceBuffer<f32>,
    weights: &DeviceBuffer<f32>,
    output: &mut DeviceBuffer<f32>,
    rows: usize,
    columns: usize,
    inner: usize,
    tile_m: u32,
) -> CudaResult<()> {
    let shape = MatmulShape {
        rows: rows as u32,
        columns: columns as u32,
        inner: inner as u32,
        input_stride: inner as u32,
        weight_stride: columns as u32,
        output_stride: columns as u32,
        input_offset: 0,
        weight_offset: 0,
        output_offset: 0,
    };
    if tile_m == 128 {
        let launch = module
            .prepare_matmul_turing128(LaunchConfig2D::new(
                (columns.div_ceil(64) as u32, rows.div_ceil(128) as u32),
                (256, 1),
                0,
            ))
            .map_err(cuda_error)?;
        return module
            .matmul_turing128(
                stream,
                &launch,
                input,
                weights,
                cuda_host::RowWidth::new(output, columns as u32),
                shape,
            )
            .map_err(cuda_error);
    }
    matmul(module, stream, input, weights, output, rows, columns, inner)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn matmul_f16(
    module: &fbt_model::LoadedModule,
    stream: &CudaStream,
    input: &DeviceBuffer<u16>,
    weights_t: &DeviceBuffer<u16>,
    output: &mut DeviceBuffer<f32>,
    rows: usize,
    columns: usize,
    inner: usize,
    scale: f32,
) -> CudaResult<()> {
    let shape = MatmulShape {
        rows: rows as u32,
        columns: columns as u32,
        inner: inner as u32,
        input_stride: inner as u32,
        weight_stride: inner as u32,
        output_stride: columns as u32,
        input_offset: 0,
        weight_offset: 0,
        output_offset: 0,
    };
    let launch = module
        .prepare_matmul_f16(LaunchConfig2D::new(
            (columns.div_ceil(32) as u32, rows.div_ceil(64) as u32),
            (256, 1),
            0,
        ))
        .map_err(cuda_error)?;
    module
        .matmul_f16(
            stream,
            &launch,
            input,
            weights_t,
            cuda_host::RowWidth::new(output, columns as u32),
            shape,
            scale,
        )
        .map_err(cuda_error)
}
