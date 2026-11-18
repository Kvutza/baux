use std::time::Instant;

use baux::artifact::json::{Value, json};
use baux::semantics::muon::reference;
use baux_cuda_device::muon::{Shape, Step};
use cuda_core::{CudaContext, CudaStream, DeviceBuffer};

use super::aux::{Adam, MeqMatrix, MeqVector};
use super::polar::{Muon, MuonVs, Workspace};
use crate::{CudaResult, cuda_error, timing_event};

/// Timings for model-shaped matrix banks with a fixed arithmetic gradient
/// fixture. This deliberately reports full-training-loop=false.
pub fn measure() -> CudaResult<Value> {
    let context = CudaContext::new(0).map_err(cuda_error)?;
    let stream = context.default_stream();
    let mut records = Vec::new();
    for (rows, cols, batch) in [(32, 48, 2), (512, 640, 5), (512, 512, 65)] {
        let shape = Shape::new(rows, cols, batch)?;
        let count = shape.elements();
        let mut weights =
            DeviceBuffer::from_host(&stream, &vec![0x3800u16; count]).map_err(cuda_error)?;
        let fixture = (0..count)
            .map(|i| ((i * 17 + i / 7) % 127) as f32 / 127.0 - 0.5)
            .collect::<Vec<_>>();
        let mut gradient = DeviceBuffer::from_host(&stream, &fixture).map_err(cuda_error)?;
        let mut workspace = Workspace::new(&stream, shape)?;
        let mut optimizer = Muon::new(&stream, &workspace, shape, &weights)?;
        for repeat in 0..4 {
            gradient
                .copy_from_host(&stream, &fixture)
                .map_err(cuda_error)?;
            stream.synchronize().map_err(cuda_error)?;
            let start = Instant::now();
            let gpu_start = timing_event(&stream)?;
            optimizer.step(
                &stream,
                &mut workspace,
                &mut weights,
                &mut gradient,
                Step::default(),
            )?;
            let gpu_end = timing_event(&stream)?;
            let encode_ms = start.elapsed().as_secs_f64() * 1000.0;
            stream.synchronize().map_err(cuda_error)?;
            let wall_ms = start.elapsed().as_secs_f64() * 1000.0;
            let observed = weights.to_host_vec(&stream).map_err(cuda_error)?;
            let invalid = observed.iter().filter(|v| **v & 0x7c00 == 0x7c00).count();
            records.push(json!({
                "rows": rows,
                "cols": cols,
                "batch": batch,
                "repeat": repeat,
                "warmup": repeat == 0,
                "encode-ms": encode_ms,
                "wall-ms": wall_ms,
                "gpu-ms": gpu_start.elapsed_ms(&gpu_end).map_err(cuda_error)?,
                "state-bytes": optimizer.state_bytes(),
                "workspace-bytes": workspace.bytes(),
                "invalid-weights": invalid,
            }));
        }
    }
    Ok(json!({
        "schema": "baux.muon-kernels.v1",
        "hardware": context.device_name().map_err(cuda_error)?,
        "variant": "polar-express-5",
        "full-training-loop": false,
        "gradient": "fixed-arithmetic-fixture",
        "records": records,
        "parity": verify()?,
    }))
}

pub fn verify() -> CudaResult<Value> {
    let context = CudaContext::new(0).map_err(cuda_error)?;
    let stream = context.default_stream();
    let mut records = Vec::new();
    for (rows, cols, batch) in [
        (3, 5, 2),
        (5, 3, 2),
        (8, 8, 2),
        (17, 29, 2),
        (29, 17, 2),
        (33, 33, 2),
        (64, 96, 3),
    ] {
        let shape = Shape::new(rows, cols, batch)?;
        let count = shape.elements();
        let mut weights =
            DeviceBuffer::from_host(&stream, &vec![0x3800u16; count]).map_err(cuda_error)?;
        let mut workspace = Workspace::new(&stream, shape)?;
        let mut optimizer = Muon::new(&stream, &workspace, shape, &weights)?;
        let mut expected = vec![0.5f64; count];
        let mut momentum = vec![0.0f64; count];
        for round in 0..4 {
            let fixture = reference::fixture(shape, round);
            let mut gradient = DeviceBuffer::from_host(&stream, &fixture).map_err(cuda_error)?;
            let step = Step {
                decay: 0.01,
                ..Step::default()
            };
            reference::muon(shape, &mut expected, &mut momentum, &fixture, step);
            optimizer.step(&stream, &mut workspace, &mut weights, &mut gradient, step)?;
            let actual = weights.to_host_vec(&stream).map_err(cuda_error)?;
            records.push(json!({"optimizer":"muon","rows":rows,"cols":cols,"batch":batch,"round":round,"max-abs-error":reference::error(&actual,&expected)?}));
        }
    }
    verify_adam(&stream, &mut records)?;
    check_vs(&stream, &mut records)?;
    check_matrix(&stream, &mut records)?;
    check_vector(&stream, &mut records)?;
    Ok(json!({"reference":"fp64","tolerance":0.001,"passed":true,"records":records}))
}

fn verify_adam(stream: &CudaStream, records: &mut Vec<Value>) -> CudaResult<()> {
    for count in [1usize, 3, 64, 4099] {
        let mut weights =
            DeviceBuffer::from_host(stream, &vec![0x3800u16; count]).map_err(cuda_error)?;
        let mut optimizer = Adam::new(stream, &weights)?;
        let mut expected = vec![0.5f64; count];
        let mut first = vec![0.0f64; count];
        let mut second = vec![0.0f64; count];
        for round in 0..4 {
            let fixture: Vec<f32> = (0..count)
                .map(|i| ((i * 17 + round * 31) % 127) as f32 / 127.0 - 0.5)
                .collect();
            let gradient = DeviceBuffer::from_host(stream, &fixture).map_err(cuda_error)?;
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
            optimizer.step(stream, &mut weights, &gradient, step)?;
            let actual = weights.to_host_vec(stream).map_err(cuda_error)?;
            records.push(json!({"optimizer":"adamw","count":count,"round":round,"max-abs-error":reference::error(&actual,&expected)?}));
        }
    }
    Ok(())
}

fn check_vs(stream: &CudaStream, records: &mut Vec<Value>) -> CudaResult<()> {
    for (rows, cols, batch) in [
        (3, 5, 2),
        (5, 3, 2),
        (8, 8, 2),
        (17, 29, 2),
        (29, 17, 2),
        (64, 96, 3),
    ] {
        let shape = Shape::new(rows, cols, batch)?;
        let count = shape.elements();
        let mut weights =
            DeviceBuffer::from_host(stream, &vec![0x3800u16; count]).map_err(cuda_error)?;
        let mut workspace = Workspace::new(stream, shape)?;
        let mut optimizer = MuonVs::new(stream, &workspace, shape, &weights)?;
        let mut expected = vec![0.5f64; count];
        let mut momentum = vec![0.0f64; count];
        let mut variance = vec![0.0f64; count];
        for round in 0..4 {
            let fixture = reference::skewed(shape, round);
            let mut gradient = DeviceBuffer::from_host(stream, &fixture).map_err(cuda_error)?;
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
            optimizer.step(stream, &mut workspace, &mut weights, &mut gradient, step)?;
            let actual = weights.to_host_vec(stream).map_err(cuda_error)?;
            records.push(json!({"optimizer":"muon-vs","rows":rows,"cols":cols,"batch":batch,"round":round,"max-abs-error":reference::error(&actual,&expected)?}));
        }
    }
    Ok(())
}

fn check_matrix(stream: &CudaStream, records: &mut Vec<Value>) -> CudaResult<()> {
    let (arows, acols) = (17u32, 37u32);
    let acount = (arows * acols) as usize;
    let mut aweights =
        DeviceBuffer::from_host(stream, &vec![0x3800u16; acount]).map_err(cuda_error)?;
    let mut ameq = MeqMatrix::new(stream, arows, acols, &aweights)?;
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
        let gbuf = DeviceBuffer::from_host(stream, &grad).map_err(cuda_error)?;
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
        ameq.step(stream, &mut aweights, &gbuf, step)?;
        let actual = aweights.to_host_vec(stream).map_err(cuda_error)?;
        records.push(json!({"optimizer":"meq-matrix","rows":arows,"cols":acols,"round":round,"max-abs-error":reference::error(&actual,&aexp)?}));
    }
    Ok(())
}

fn check_vector(stream: &CudaStream, records: &mut Vec<Value>) -> CudaResult<()> {
    let vcount = 10_003usize;
    let mut vweights =
        DeviceBuffer::from_host(stream, &vec![0x3800u16; vcount]).map_err(cuda_error)?;
    let mut vmeq = MeqVector::new(stream, &vweights)?;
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
        let gbuf = DeviceBuffer::from_host(stream, &grad).map_err(cuda_error)?;
        let step = Step {
            decay: 0.01,
            ..Step::muon_vs()
        };
        reference::meq_vector(&mut vexp, &mut vmom, &grad, step);
        vmeq.step(stream, &mut vweights, &gbuf, step)?;
        let actual = vweights.to_host_vec(stream).map_err(cuda_error)?;
        records.push(json!({"optimizer":"meq-vector","count":vcount,"round":round,"max-abs-error":reference::error(&actual,&vexp)?}));
    }
    Ok(())
}
