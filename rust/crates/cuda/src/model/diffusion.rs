use super::*;
use crate::capture::copy_prefix;
use crate::tile_exec::{TileModule, device_sm, find_tileiras, pick_version, probe_tileiras};
use baux_opt::semantics::ir::KernelSpec;
use baux_opt::semantics::ir::bo;
use baux_opt::semantics::ir::ops as irops;
use baux_opt::semantics::ir::tileir::TileIrVersion;

fn tile_ver(ctx: &Arc<CudaContext>) -> CudaResult<TileIrVersion> {
    let (maj, min, sm) = device_sm(ctx)?;
    let avail = probe_tileiras().ok_or_else(|| {
        format!(
            "tileiras not found at {} (requires CUDA 13.2/13.3+)",
            find_tileiras().display()
        )
    })?;
    pick_version(maj, min, &avail)
        .ok_or_else(|| format!("no compatible Tile IR version for sm_{sm}"))
}

/// Sample sub-chunk rows (noise/score scratch sizing; readout already
/// bounds chunks to 512 rows via the logits capacity).
const CHUNK: u32 = 128;

/// Compiled TileIR modules for the diffusion embed/sample/project stages
/// (specs in `semantics::ir::ops`, parity-proven in `tile_exec`).
struct DiffMods {
    blend: TileModule,
    scale: TileModule,
    apply: TileModule,
    pool: TileModule,
    proj: TileModule,
    scatter: TileModule,
}

/// Shared Gumbel sampling chain (max → score → pick, plus sum/prob when a
/// confidence buffer is supplied) used by both diffusion and plain
/// autoregressive readout. Host fills per-token uniforms with the device
/// splitmix64 stream; the Gumbel transform runs on-device in `diff_score`.
pub(crate) struct SampleCore {
    maxr: TileModule,
    score: TileModule,
    pick: TileModule,
    sum: TileModule,
    prob: TileModule,
    maxb: DeviceBuffer<f32>,
    valb: DeviceBuffer<f32>,
    total: DeviceBuffer<f32>,
    scoreb: DeviceBuffer<f32>,
    noise: DeviceBuffer<f32>,
}

pub(crate) struct DiffusionState {
    mods: DiffMods,
    core: SampleCore,
    pub confidence: DeviceBuffer<f32>,
    pub index: DeviceBuffer<f32>,
    tmp: DeviceBuffer<f32>,
    scale: DeviceBuffer<f32>,
    selv: DeviceBuffer<f32>,
    pooled: DeviceBuffer<f32>,
    projv: DeviceBuffer<f32>,
    pub block: u32,
}

impl SampleCore {
    pub(super) fn new(ctx: &Arc<CudaContext>, stream: &CudaStream) -> CudaResult<Self> {
        let ver = tile_ver(ctx)?;
        let load = |spec: &KernelSpec| -> CudaResult<TileModule> {
            TileModule::from_spec(ctx.clone(), spec, ver)
        };
        let zeroed = |len: usize| -> CudaResult<DeviceBuffer<f32>> {
            DeviceBuffer::zeroed(stream, len).map_err(cuda_error)
        };
        Ok(Self {
            maxr: load(&irops::diff_max())?,
            score: load(&irops::diff_score())?,
            pick: load(&bo::bo_topk(true))?,
            sum: load(&irops::diff_sum())?,
            prob: load(&irops::diff_prob())?,
            maxb: zeroed(512)?,
            valb: zeroed(512)?,
            total: zeroed(512)?,
            scoreb: zeroed((CHUNK as usize) * VOCAB)?,
            noise: zeroed((CHUNK as usize) * VOCAB)?,
        })
    }

    /// Gumbel sample over `count` rows of `logits` starting at global row
    /// `first`, in `CHUNK`-row sub-chunks. Host fills per-token uniforms
    /// with the device splitmix64 stream (bitwise-identical draws); the
    /// Gumbel transform runs on-device in `diff_score`. Picked indices
    /// are written as exact F32 values into the U32 `tokens` storage.
    /// When `conf` is supplied, chosen-token confidences are written to
    /// its `first..first+count` slice.
    pub(super) fn run(
        &self,
        stream: &CudaStream,
        logits: &DeviceBuffer<f32>,
        tokens: &mut DeviceBuffer<u32>,
        temp: f32,
        seed: u64,
        first: u32,
        count: u32,
        conf: Option<&DeviceBuffer<f32>>,
    ) -> CudaResult<()> {
        let vocab = VOCAB as u32;
        let mut off = 0u32;
        while off < count {
            let n = CHUNK.min(count - off);
            let grow = first + off;
            let mut noise = Vec::with_capacity((n * vocab) as usize);
            for r in 0..n {
                for tok in 0..vocab {
                    let mut hash = seed ^ ((u64::from(grow + r)) << 32) ^ u64::from(tok);
                    hash = (hash ^ (hash >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                    hash = (hash ^ (hash >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
                    hash ^= hash >> 31;
                    noise.push(((hash >> 41) as f32 + 0.5) / 8388608.0);
                }
            }
            copy_prefix(&self.noise, &noise, stream)?;
            let lptr = logits.cu_deviceptr() + u64::from(off) * u64::from(vocab) * 4;
            let envv = [("rows", n), ("vocab", vocab)];
            let maxspec = irops::diff_max();
            self.maxr.launch(
                stream,
                &maxspec,
                &envv,
                &[],
                &[lptr, self.maxb.cu_deviceptr()],
            )?;
            let scorespec = irops::diff_score();
            self.score.launch(
                stream,
                &scorespec,
                &envv,
                &[temp],
                &[
                    lptr,
                    self.maxb.cu_deviceptr(),
                    self.noise.cu_deviceptr(),
                    self.scoreb.cu_deviceptr(),
                ],
            )?;
            let tokptr = tokens.cu_deviceptr() + u64::from(grow) * 4;
            let pickspec = bo::bo_topk(true);
            let envk = [("rows", n), ("cols", vocab), ("k", 1u32)];
            self.pick.launch(
                stream,
                &pickspec,
                &envk,
                &[],
                &[self.scoreb.cu_deviceptr(), self.valb.cu_deviceptr(), tokptr],
            )?;
            if conf.is_some() && temp > 0.0 {
                let sumspec = irops::diff_sum();
                self.sum.launch(
                    stream,
                    &sumspec,
                    &envv,
                    &[temp],
                    &[lptr, self.maxb.cu_deviceptr(), self.total.cu_deviceptr()],
                )?;
            }
            if let Some(conf) = conf {
                let probspec = irops::diff_prob();
                self.prob.launch(
                    stream,
                    &probspec,
                    &envv,
                    &[temp],
                    &[
                        lptr,
                        self.maxb.cu_deviceptr(),
                        self.total.cu_deviceptr(),
                        tokptr,
                        conf.cu_deviceptr() + u64::from(grow) * 4,
                    ],
                )?;
            }
            off += n;
        }
        Ok(())
    }
}

impl DiffusionState {
    fn new(model: &FbtModel, block: usize) -> CudaResult<Self> {
        let ver = tile_ver(&model.context)?;
        let load = |spec: &KernelSpec| -> CudaResult<TileModule> {
            TileModule::from_spec(model.context.clone(), spec, ver)
        };
        let mods = DiffMods {
            blend: load(&irops::diff_blend())?,
            scale: load(&irops::diff_scale())?,
            apply: load(&irops::diff_apply())?,
            pool: load(&irops::diff_pool())?,
            proj: load(&irops::diff_proj())?,
            scatter: load(&irops::diff_scatter())?,
        };
        let core = SampleCore::new(&model.context, &model.stream)?;
        let mut sel = vec![0.0f32; 640 * 64];
        for l in 0..64 {
            for h in 0..8 {
                sel[(h * 64 + l) * 64 + l] = 1.0;
            }
        }
        let zeroed = |len: usize| -> CudaResult<DeviceBuffer<f32>> {
            DeviceBuffer::zeroed(&model.stream, len).map_err(cuda_error)
        };
        Ok(Self {
            mods,
            core,
            confidence: zeroed(model.rows)?,
            index: zeroed(model.rows * 640)?,
            tmp: zeroed(model.rows * 512)?,
            scale: zeroed(model.rows)?,
            selv: DeviceBuffer::from_host(&model.stream, &sel).map_err(cuda_error)?,
            pooled: zeroed(model.rows * 64)?,
            projv: zeroed(model.rows * 64)?,
            block: block as u32,
        })
    }

    /// Embed blend+scale+apply into `out` ([rows, 512]).
    pub(super) fn embed(
        &self,
        stream: &CudaStream,
        wemb: &DeviceBuffer<f32>,
        tokens: &DeviceBuffer<u32>,
        mask: &DeviceBuffer<f32>,
        out: &mut DeviceBuffer<f32>,
        rows: u32,
    ) -> CudaResult<()> {
        let envw = [("rows", rows), ("width", 512), ("vocab", VOCAB as u32)];
        let blend = irops::diff_blend();
        self.mods.blend.launch(
            stream,
            &blend,
            &envw,
            &[],
            &[
                tokens.cu_deviceptr(),
                self.confidence.cu_deviceptr(),
                wemb.cu_deviceptr(),
                mask.cu_deviceptr(),
                self.tmp.cu_deviceptr(),
            ],
        )?;
        let env2 = [("rows", rows), ("width", 512)];
        let scale = irops::diff_scale();
        self.mods.scale.launch(
            stream,
            &scale,
            &env2,
            &[],
            &[
                self.tmp.cu_deviceptr(),
                self.confidence.cu_deviceptr(),
                self.scale.cu_deviceptr(),
            ],
        )?;
        let apply = irops::diff_apply();
        self.mods.apply.launch(
            stream,
            &apply,
            &env2,
            &[],
            &[
                self.tmp.cu_deviceptr(),
                self.scale.cu_deviceptr(),
                out.cu_deviceptr(),
            ],
        )
    }

    /// Gumbel sample with confidence readout (see `SampleCore::run`).
    pub(super) fn sample(
        &self,
        stream: &CudaStream,
        logits: &DeviceBuffer<f32>,
        tokens: &mut DeviceBuffer<u32>,
        temp: f32,
        seed: u64,
        first: u32,
        count: u32,
    ) -> CudaResult<()> {
        self.core.run(
            stream,
            logits,
            tokens,
            temp,
            seed,
            first,
            count,
            Some(&self.confidence),
        )
    }

    /// Index projection: pool heads, project, scatter into head 0 of
    /// `self.index` ([rows, 640]).
    pub(super) fn project(
        &self,
        stream: &CudaStream,
        qkv: &DeviceBuffer<f32>,
        widx: &DeviceBuffer<f32>,
        rows: u32,
    ) -> CudaResult<()> {
        let envh = [("rows", rows), ("hd", 640), ("d", 64)];
        let poolspec = irops::diff_pool();
        self.mods.pool.launch(
            stream,
            &poolspec,
            &envh,
            &[],
            &[
                qkv.cu_deviceptr(),
                self.selv.cu_deviceptr(),
                self.pooled.cu_deviceptr(),
            ],
        )?;
        let envd = [("rows", rows), ("d", 64)];
        let projspec = irops::diff_proj();
        self.mods.proj.launch(
            stream,
            &projspec,
            &envd,
            &[],
            &[
                self.pooled.cu_deviceptr(),
                widx.cu_deviceptr(),
                self.projv.cu_deviceptr(),
            ],
        )?;
        let scatspec = irops::diff_scatter();
        self.mods.scatter.launch(
            stream,
            &scatspec,
            &envh,
            &[],
            &[self.projv.cu_deviceptr(), self.index.cu_deviceptr()],
        )
    }
}

impl FbtModel {
    pub fn denoise(
        &mut self,
        prompt: &[u32],
        visits: usize,
        temperature: f32,
        seed: u64,
        steps: usize,
        block: usize,
        soft: bool,
    ) -> CudaResult<GenerationOutput> {
        if self.weights.diffusion.is_none()
            || self.rows != self.sequence
            || prompt.is_empty()
            || prompt.len() >= self.rows
            || prompt.iter().any(|&token| token >= VOCAB as u32)
            || !temperature.is_finite()
            || temperature < 0.0
            || !(1..=64).contains(&steps)
            || !(128..=4096).contains(&block)
            || !block.is_power_of_two()
            || prompt.len() % block != 0
        {
            return Err(
                "diffusion requires its own checkpoint, one complete context, a block-aligned \
                 prompt, block=128..4096, steps=1..64, and finite nonnegative temperature"
                    .into(),
            );
        }
        let plan = recurrence::RecurrentCore::selective_fbt().layer_visits(5, visits)?;
        self.diffusion = Some(DiffusionState::new(self, block)?);
        let wall = Instant::now();
        let mut tokens = vec![u32::MAX; self.rows];
        tokens[..prompt.len()].copy_from_slice(prompt);
        let mut confidence = vec![0.0; self.rows];
        confidence[..prompt.len()].fill(1.0);
        copy_prefix(&self.scratch.tokens, &tokens, &self.stream)?;
        copy_prefix(
            &self.diffusion.as_ref().unwrap().confidence,
            &confidence,
            &self.stream,
        )?;
        let start = timing_event(&self.stream)?;
        for step in 0..steps {
            let step_seed = mix(seed ^ step as u64 ^ 0x6469_6666);
            self.enqueue(&plan, temperature, step_seed)?;
            let proposed = read_prefix(&self.scratch.sampled, &self.stream, self.rows)?;
            confidence = read_prefix(
                &self.diffusion.as_ref().unwrap().confidence,
                &self.stream,
                self.rows,
            )?;
            for position in prompt.len()..self.rows {
                if proposed[position] >= VOCAB as u32 || !confidence[position].is_finite() {
                    return Err("diffusion produced an invalid token or probability".into());
                }
                tokens[position] = proposed[position];
                confidence[position] = if step + 1 == steps || !soft {
                    1.0
                } else {
                    confidence[position].clamp(0.0, 1.0)
                };
            }
            confidence[..prompt.len()].fill(1.0);
            copy_prefix(&self.scratch.tokens, &tokens, &self.stream)?;
            copy_prefix(
                &self.diffusion.as_ref().unwrap().confidence,
                &confidence,
                &self.stream,
            )?;
        }
        let end = timing_event(&self.stream)?;
        self.stream.synchronize().map_err(cuda_error)?;
        self.context.check_err().map_err(cuda_error)?;
        self.diffusion = None;
        Ok(GenerationOutput {
            tokens,
            frontiers: vec![prompt.len(), self.rows],
            prompt_tokens: prompt.len(),
            passes: steps,
            visits: plan.len(),
            device_ms: start.elapsed_ms(&end).map_err(cuda_error)?,
            wall_ms: wall.elapsed().as_secs_f32() * 1000.0,
            first_wave_ms: None,
            chunk_profiles: Vec::new(),
        })
    }
}

pub(super) fn mix(value: u64) -> u64 {
    let mut value = value.wrapping_add(0x9e3779b97f4a7c15);
    value = (value ^ (value >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94d049bb133111eb);
    value ^ (value >> 31)
}
