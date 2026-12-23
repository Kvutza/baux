//! General ENN moments and joint draws after the existing device KNN scan,
//! lowered through `baux::semantics::ir::bo` (`bo_momw`, `bo_momy`, `bo_moml2`,
//! `bo_momse`, `bo_draw`).
use super::*;
extern crate metal as mtl;
use ::bo::bo::{bo_draw, bo_moml2, bo_momse, bo_momw, bo_momy};
use ::msl::metal::{arg_words, emit_metal, emit_program, launch};
use ::uop::uop::{KernelSpec, Program};
use baux::semantics::random::normal_metric;
use mtl::foreign_types::{ForeignType, ForeignTypeRef};
use mtl::{
    Buffer, BufferRef, ComputeCommandEncoderRef, ComputePipelineState, MTLCommandBufferStatus,
};

fn completed(command: &metal::CommandBufferRef) -> Result<(), String> {
    command.commit();
    command.wait_until_completed();
    if command.status() == MTLCommandBufferStatus::Error {
        return Err("Metal posterior command failed".into());
    }
    Ok(())
}

fn dispatch_spec(
    encoder: &ComputeCommandEncoderRef,
    pipe: &ComputePipelineState,
    spec: &KernelSpec,
    env: &[(&str, u32)],
    scalars: &[f32],
    bufs: &[&Buffer],
) -> Result<(), String> {
    let l = launch(spec, env)?;
    let words = arg_words(spec, env, scalars)?;
    encoder.set_compute_pipeline_state(pipe);
    for (i, b) in bufs.iter().enumerate() {
        encoder.set_buffer(i as u64, Some(b), 0);
    }
    encoder.set_bytes(
        bufs.len() as u64,
        (words.len() * 4) as u64,
        words.as_ptr().cast(),
    );
    encoder.dispatch_thread_groups(
        MTLSize::new(
            u64::from(l.groups[0]),
            u64::from(l.groups[1]),
            u64::from(l.groups[2]),
        ),
        MTLSize::new(u64::from(l.threads), 1, 1),
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn validate_posterior(
    index: &MetalIndex,
    pointer: u64,
    _byte_offset: usize,
    queries: usize,
    outcomes: &[f32],
    variances: Option<&[f32]>,
    scales: &[f32],
    k: usize,
    skip: usize,
) -> Result<(usize, usize, usize, usize, usize), String> {
    let input_k = k.checked_add(skip).ok_or("neighbor count overflow")?;
    if pointer == 0
        || queries == 0
        || !MetalIndex::supports_neighbors(input_k)
        || input_k > index.len()
        || scales.is_empty()
    {
        return Err("unsupported Metal posterior shape".into());
    }
    let metrics = scales.len();
    let count = queries
        .checked_mul(metrics)
        .ok_or("posterior size overflow")?;
    let neighbors = queries.checked_mul(k).ok_or("neighbor size overflow")?;
    let weight_count = neighbors
        .checked_mul(metrics)
        .ok_or("weight size overflow")?;
    for size in [count, neighbors, weight_count, outcomes.len()] {
        to_u32(size, "posterior extent").map_err(|e| e.to_string())?;
    }
    if outcomes.len() != index.len() * metrics
        || variances.is_some_and(|v| v.len() != outcomes.len())
    {
        return Err("posterior observation shape mismatch".into());
    }
    let bytes = queries
        .checked_mul(index.num_dim)
        .and_then(|v| v.checked_mul(4))
        .ok_or("query size overflow")?;
    Ok((input_k, count, neighbors, weight_count, bytes))
}

struct MomentWork {
    y: Buffer,
    var: Buffer,
    scale: Buffer,
    qrow: Buffer,
    mrow: Buffer,
    wsum: Buffer,
    w2sum: Buffer,
    nsum: Buffer,
}

impl MomentWork {
    fn alloc(
        rt: &crate::apple_gpu::Runtime,
        count: usize,
        metrics: usize,
        outcomes: &[f32],
        variances: Option<&[f32]>,
        scales: &[f32],
    ) -> Self {
        let qrow_v: Vec<u32> = (0..count).map(|r| (r / metrics) as u32).collect();
        let mrow_v: Vec<u32> = (0..count).map(|r| (r % metrics) as u32).collect();
        Self {
            y: rt.buffer_with(outcomes),
            var: rt.buffer_with(variances.unwrap_or(&[0.0])),
            scale: rt.buffer_with(scales),
            qrow: rt.buffer_with(&qrow_v),
            mrow: rt.buffer_with(&mrow_v),
            wsum: rt.buffer::<f32>(count),
            w2sum: rt.buffer::<f32>(count),
            nsum: rt.buffer::<f32>(count),
        }
    }
}

fn encode_moments(
    rt: &crate::apple_gpu::Runtime,
    encoder: &metal::ComputeCommandEncoderRef,
    scratch: &Scratch,
    work: &MomentWork,
    output: &MetalPosterior,
    nobs: u32,
) -> Result<(), String> {
    let shape = output.shape;
    let count = shape.queries * shape.metrics;
    let (sw, sy, sl2, sse) = (bo_momw(), bo_momy(), bo_moml2(), bo_momse());
    let msl = emit_program(&Program {
        name: "bo_moments",
        kernels: vec![sw.clone(), sy.clone(), sl2.clone(), sse.clone()],
    })?;
    let pw = rt.precise(&msl, "ENN momw", sw.name)?;
    let py = rt.precise(&msl, "ENN momy", sy.name)?;
    let pl2 = rt.precise(&msl, "ENN moml2", sl2.name)?;
    let pse = rt.precise(&msl, "ENN momse", sse.name)?;
    let env = [
        ("qm", count),
        ("q", shape.queries),
        ("k", shape.k),
        ("ink", shape.input_k),
        ("nobs", nobs),
        ("met", shape.metrics),
    ];
    let (skip_f, hasvar_f, noise_f) = (shape.skip as f32, shape.has_var as f32, shape.noise as f32);
    dispatch_spec(
        encoder,
        &pw,
        &sw,
        &env,
        &[skip_f, hasvar_f, shape.epistemic, shape.aleatoric],
        &[
            &scratch.result_distances,
            &scratch.result_indices,
            &work.var,
            &work.scale,
            &work.qrow,
            &work.mrow,
            &work.wsum,
            &output.weights,
        ],
    )?;
    dispatch_spec(
        encoder,
        &py,
        &sy,
        &env,
        &[skip_f],
        &[
            &scratch.result_indices,
            &work.y,
            &output.weights,
            &work.qrow,
            &work.mrow,
            &output.means,
        ],
    )?;
    dispatch_spec(
        encoder,
        &pl2,
        &sl2,
        &[("qm", count), ("k", shape.k)],
        &[],
        &[&output.weights, &work.w2sum, &output.l2],
    )?;
    dispatch_spec(
        encoder,
        &pse,
        &sse,
        &env,
        &[skip_f, hasvar_f, noise_f, shape.aleatoric],
        &[
            &scratch.result_indices,
            &work.var,
            &work.scale,
            &output.weights,
            &work.qrow,
            &work.mrow,
            &work.wsum,
            &work.nsum,
            &output.errors,
        ],
    )
}

impl MetalIndex {
    /// # Safety
    /// pointer is a live MTLBuffer with queries*dims contiguous FP32 values at
    /// byte_offset, synchronized by the producer before calling this method.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn device_posterior(
        &self,
        pointer: u64,
        byte_offset: usize,
        queries: usize,
        outcomes: &[f32],
        variances: Option<&[f32]>,
        scales: &[f32],
        k: usize,
        skip: usize,
        epistemic: f32,
        aleatoric: f32,
        noise: bool,
    ) -> Result<MetalPosterior, String> {
        let (input_k, count, neighbors, weight_count, bytes) = validate_posterior(
            self,
            pointer,
            byte_offset,
            queries,
            outcomes,
            variances,
            scales,
            k,
            skip,
        )?;
        // SAFETY: DLPack supplies the retained Objective-C MTLBuffer, not a CPU
        // data pointer. It remains alive through command completion below.
        let source = unsafe { BufferRef::from_ptr(pointer as *mut _) };
        if !byte_offset.is_multiple_of(4)
            || byte_offset
                .checked_add(bytes)
                .is_none_or(|v| v as u64 > source.length())
            || source.device().as_ptr() != self.runtime.device.as_ptr()
        {
            return Err("Metal query extent or device mismatch".into());
        }
        let mut scratch = Scratch::new(&self.runtime);
        scratch.ensure(&self.runtime, self.num_dim, queries, input_k);
        scratch.ensure_tree(
            &self.runtime,
            queries,
            input_k,
            plan_lists(Plan::Wide, self.len()),
            2,
        );
        let shape = Shape {
            queries: to_u32(queries, "queries").map_err(|e| e.to_string())?,
            metrics: to_u32(scales.len(), "metrics").map_err(|e| e.to_string())?,
            input_k: input_k as u32,
            k: k as u32,
            skip: skip as u32,
            has_var: u32::from(variances.is_some()),
            noise: u32::from(noise),
            seeds: 0,
            epistemic,
            aleatoric,
        };
        let mut output = MetalPosterior {
            runtime: Arc::clone(&self.runtime),
            means: self.runtime.buffer::<f32>(count),
            errors: self.runtime.buffer::<f32>(count),
            weights: self.runtime.buffer::<f32>(weight_count),
            indices: self.runtime.buffer::<u32>(neighbors),
            l2: self.runtime.buffer::<f32>(count),
            shape,
        };
        let work = MomentWork::alloc(
            &self.runtime,
            count,
            scales.len(),
            outcomes,
            variances,
            scales,
        );
        let command = self.runtime.queue.new_command_buffer();
        let blit = command.new_blit_command_encoder();
        blit.copy_from_buffer(source, byte_offset as u64, &scratch.query, 0, bytes as u64);
        blit.end_encoding();
        self.encode_tree(&scratch, Plan::Wide, command, queries, input_k)?;
        let encoder = command.new_compute_command_encoder();
        encode_moments(
            &self.runtime,
            encoder,
            &scratch,
            &work,
            &output,
            self.len() as u32,
        )?;
        encoder.end_encoding();
        completed(command)?;

        let raw_ids =
            crate::apple_gpu::buffer_slice::<u32>(&scratch.result_indices, queries * input_k)?;
        let mut selected = Vec::with_capacity(neighbors);
        for q in 0..queries {
            for j in 0..k {
                selected.push(raw_ids[q * input_k + skip + j]);
            }
        }
        output.indices = self.runtime.buffer_with(&selected);
        Ok(output)
    }
}

impl MetalPosterior {
    pub(crate) fn draw(&self, seeds: &[u64]) -> Result<Buffer, String> {
        if seeds.is_empty() {
            return Err("draw seeds must be nonempty".into());
        }
        let queries = self.shape.queries as usize;
        let metrics = self.shape.metrics as usize;
        let k = self.shape.k as usize;
        let qm = queries.checked_mul(metrics).ok_or("draw qm overflow")?;
        let sqm = seeds.len().checked_mul(qm).ok_or("draw size overflow")?;
        let sqmk = sqm.checked_mul(k).ok_or("draw znorm overflow")?;
        to_u32(sqm, "draw extent").map_err(|e| e.to_string())?;
        to_u32(sqmk, "draw znorm extent").map_err(|e| e.to_string())?;

        let selected = crate::apple_gpu::buffer_slice::<u32>(&self.indices, queries * k)?;
        let mut znorm_v = Vec::with_capacity(sqmk);
        let mut rmod_v = Vec::with_capacity(sqm);
        for &seed in seeds {
            for r in 0..qm {
                let q = r / metrics;
                let m = r % metrics;
                rmod_v.push(r as u32);
                for j in 0..k {
                    let row_id = selected[q * k + j];
                    znorm_v.push(normal_metric(seed, i64::from(row_id), m) as f32);
                }
            }
        }
        let znorm = self.runtime.buffer_with(&znorm_v);
        let rmod = self.runtime.buffer_with(&rmod_v);
        let zsum = self.runtime.buffer::<f32>(sqm);
        let output = self.runtime.buffer::<f32>(sqm);

        let sdraw = bo_draw();
        let msl = emit_metal(&sdraw)?;
        let pdraw = self.runtime.precise(&msl, "ENN draw", sdraw.name)?;
        let command = self.runtime.queue.new_command_buffer();
        let encoder = command.new_compute_command_encoder();
        dispatch_spec(
            encoder,
            &pdraw,
            &sdraw,
            &[("sqm", sqm as u32), ("qm", qm as u32), ("k", self.shape.k)],
            &[],
            &[
                &self.weights,
                &znorm,
                &self.means,
                &self.errors,
                &self.l2,
                &rmod,
                &zsum,
                &output,
            ],
        )?;
        encoder.end_encoding();
        completed(command)?;
        Ok(output)
    }
}
