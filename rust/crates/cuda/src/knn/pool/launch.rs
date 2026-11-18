use std::mem::size_of;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use baux::semantics::abi::ArmDecision;
use baux::semantics::optimizer::trust_region::RoundPlan;
use baux_cuda_device as dev;
use cuda_core::{CudaEvent, CudaStream, DeviceBuffer, LaunchConfig1D, PinnedHostBuffer};

use super::family::PoolKind;
use super::mods::{self, PoolModifiers};
use super::plan::{self, ProposalHost, RoundPrep};
use crate::capture::{self, CudaResult};
use crate::knn::{CudaIndex, CudaScratch, next_capacity};

pub struct FencedProposal {
    rows: DeviceBuffer<f32>,
    decisions: DeviceBuffer<ArmDecision>,
    selected: DeviceBuffer<u32>,
    fence: CudaEvent,
    stream: Arc<CudaStream>,
    _staging: PinnedHostBuffer<f32>,
    _dirs: PinnedHostBuffer<u32>,
    synced: AtomicBool,
    pub num_arms: usize,
    pub num_dim: usize,
    pub kind: &'static str,
}

impl FencedProposal {
    pub fn fence(&self) -> &CudaEvent {
        &self.fence
    }

    pub fn stream(&self) -> &Arc<CudaStream> {
        &self.stream
    }

    pub fn rows_buf(&self) -> &DeviceBuffer<f32> {
        &self.rows
    }

    pub fn arms_buf(&self) -> &DeviceBuffer<ArmDecision> {
        &self.decisions
    }

    pub fn ids_buf(&self) -> &DeviceBuffer<u32> {
        &self.selected
    }

    pub fn rows_ptr(&self) -> u64 {
        self.rows.cu_deviceptr()
    }

    pub fn arms_ptr(&self) -> u64 {
        self.decisions.cu_deviceptr()
    }

    pub fn synchronize(&self) -> CudaResult<()> {
        if !self.synced.load(Ordering::Acquire) {
            self.fence.synchronize().map_err(capture::cuda_error)?;
            self.synced.store(true, Ordering::Release);
        }
        Ok(())
    }

    pub fn materialize(&self, mods_in: Option<&PoolModifiers>) -> CudaResult<ProposalHost> {
        self.synchronize()?;
        let row_len = self
            .num_arms
            .checked_mul(self.num_dim)
            .ok_or("CUDA proposal row size overflow")?;
        let mut rows = capture::read_prefix(&self.rows, &self.stream, row_len)?;
        let decisions = capture::read_prefix(&self.decisions, &self.stream, self.num_arms)?;
        let selected = capture::read_prefix(&self.selected, &self.stream, self.num_arms)?;
        mods::snap_rows(&mut rows, self.num_arms, self.num_dim, mods_in);
        Ok(ProposalHost {
            rows,
            decisions,
            selected,
            num_arms: self.num_arms,
            num_dim: self.num_dim,
            kind: self.kind,
        })
    }
}

impl Drop for FencedProposal {
    fn drop(&mut self) {
        if !self.synced.load(Ordering::Acquire) {
            let _ = self.fence.synchronize();
        }
    }
}

pub struct PoolScratch {
    out_cap: usize,
    var_cap: usize,
    mod_cap: usize,
    dim_cap: usize,
    dir_cap: usize,
    score_cap: usize,
    mean_cap: usize,
    err_cap: usize,
    state_cap: usize,
    outcomes: DeviceBuffer<f32>,
    variances: DeviceBuffer<f32>,
    mods: DeviceBuffer<f32>,
    weights: DeviceBuffer<f32>,
    center: DeviceBuffer<f32>,
    scale: DeviceBuffer<f32>,
    lower: DeviceBuffer<f32>,
    upper: DeviceBuffer<f32>,
    dirs: DeviceBuffer<u32>,
    scores: DeviceBuffer<f32>,
    means: DeviceBuffer<f32>,
    errors: DeviceBuffer<f32>,
    state: DeviceBuffer<u32>,
}

impl PoolScratch {
    pub(in crate::knn) fn new(stream: &CudaStream) -> CudaResult<Self> {
        Ok(Self {
            out_cap: 1,
            var_cap: 1,
            mod_cap: 1,
            dim_cap: 1,
            dir_cap: 1,
            score_cap: 1,
            mean_cap: 1,
            err_cap: 1,
            state_cap: 1,
            outcomes: DeviceBuffer::zeroed(stream, 1).map_err(capture::cuda_error)?,
            variances: DeviceBuffer::zeroed(stream, 1).map_err(capture::cuda_error)?,
            mods: DeviceBuffer::zeroed(stream, 1).map_err(capture::cuda_error)?,
            weights: DeviceBuffer::zeroed(stream, 1).map_err(capture::cuda_error)?,
            center: DeviceBuffer::zeroed(stream, 1).map_err(capture::cuda_error)?,
            scale: DeviceBuffer::zeroed(stream, 1).map_err(capture::cuda_error)?,
            lower: DeviceBuffer::zeroed(stream, 1).map_err(capture::cuda_error)?,
            upper: DeviceBuffer::zeroed(stream, 1).map_err(capture::cuda_error)?,
            dirs: DeviceBuffer::zeroed(stream, 1).map_err(capture::cuda_error)?,
            scores: DeviceBuffer::zeroed(stream, 1).map_err(capture::cuda_error)?,
            means: DeviceBuffer::zeroed(stream, 1).map_err(capture::cuda_error)?,
            errors: DeviceBuffer::zeroed(stream, 1).map_err(capture::cuda_error)?,
            state: DeviceBuffer::zeroed(stream, 1).map_err(capture::cuda_error)?,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn ensure(
        &mut self,
        stream: &CudaStream,
        outcomes: usize,
        variances: usize,
        mods_len: usize,
        dims: usize,
        dirs: usize,
        scores: usize,
        means: usize,
        cands: usize,
    ) -> CudaResult<()> {
        let out_cap = next_capacity(outcomes)?;
        let var_cap = next_capacity(variances)?;
        let mod_cap = next_capacity(mods_len)?;
        let dim_cap = next_capacity(dims)?;
        let dir_cap = next_capacity(dirs)?;
        let score_cap = next_capacity(scores)?;
        let mean_cap = next_capacity(means)?;
        let err_cap = next_capacity(cands.saturating_mul(4))?;
        let state_cap = next_capacity(cands.saturating_mul(2))?;
        if out_cap > self.out_cap {
            self.outcomes = DeviceBuffer::zeroed(stream, out_cap).map_err(capture::cuda_error)?;
            self.out_cap = out_cap;
        }
        if var_cap > self.var_cap {
            self.variances = DeviceBuffer::zeroed(stream, var_cap).map_err(capture::cuda_error)?;
            self.var_cap = var_cap;
        }
        if mod_cap > self.mod_cap {
            self.mods = DeviceBuffer::zeroed(stream, mod_cap).map_err(capture::cuda_error)?;
            self.mod_cap = mod_cap;
        }
        if dim_cap > self.dim_cap {
            self.weights = DeviceBuffer::zeroed(stream, dim_cap).map_err(capture::cuda_error)?;
            self.center = DeviceBuffer::zeroed(stream, dim_cap).map_err(capture::cuda_error)?;
            self.scale = DeviceBuffer::zeroed(stream, dim_cap).map_err(capture::cuda_error)?;
            self.lower = DeviceBuffer::zeroed(stream, dim_cap).map_err(capture::cuda_error)?;
            self.upper = DeviceBuffer::zeroed(stream, dim_cap).map_err(capture::cuda_error)?;
            self.dim_cap = dim_cap;
        }
        if dir_cap > self.dir_cap {
            self.dirs = DeviceBuffer::zeroed(stream, dir_cap).map_err(capture::cuda_error)?;
            self.dir_cap = dir_cap;
        }
        if score_cap > self.score_cap {
            self.scores = DeviceBuffer::zeroed(stream, score_cap).map_err(capture::cuda_error)?;
            self.score_cap = score_cap;
        }
        if mean_cap > self.mean_cap {
            self.means = DeviceBuffer::zeroed(stream, mean_cap).map_err(capture::cuda_error)?;
            self.mean_cap = mean_cap;
        }
        if err_cap > self.err_cap {
            self.errors = DeviceBuffer::zeroed(stream, err_cap).map_err(capture::cuda_error)?;
            self.err_cap = err_cap;
        }
        if state_cap > self.state_cap {
            self.state = DeviceBuffer::zeroed(stream, state_cap).map_err(capture::cuda_error)?;
            self.state_cap = state_cap;
        }
        Ok(())
    }
}

struct PoolInputs<'a> {
    out_col: &'a [f32],
    var_col: &'a [f32],
    mod_buf: &'a [f32],
    weights: &'a [f32],
    center: &'a [f32],
    scale: &'a [f32],
    lower: &'a [f32],
    upper: &'a [f32],
    dirs: &'a [u32],
}

unsafe fn stage_slice(
    dst: u64,
    staging: &PinnedHostBuffer<f32>,
    offset: usize,
    len: usize,
    stream: &CudaStream,
) -> CudaResult<()> {
    if len == 0 {
        return Ok(());
    }
    unsafe {
        cuda_core::simt::memory::memcpy_htod_async(
            dst,
            staging.as_slice()[offset..offset + len].as_ptr(),
            len * size_of::<f32>(),
            stream.cu_stream(),
        )
        .map_err(capture::cuda_error)
    }
}

impl CudaIndex {
    fn check_pool(
        &self,
        round_plan: &RoundPlan,
        outcomes: &[f32],
        variances: Option<&[f32]>,
        m_cnt: usize,
    ) -> CudaResult<()> {
        if round_plan.num_dim != self.dims {
            return Err("CUDA proposal plan dimension does not match index".to_string());
        }
        if self.row_count > 0 && outcomes.len() < self.row_count * m_cnt {
            return Err(
                "CUDA proposal outcomes shape is smaller than history * metrics".to_string(),
            );
        }
        if let Some(v) = variances
            && v.len() < self.row_count * m_cnt
        {
            return Err(
                "CUDA proposal variances shape is smaller than history * metrics".to_string(),
            );
        }
        Ok(())
    }

    fn stage_pool(
        &self,
        scratch: &CudaScratch,
        inputs: PoolInputs<'_>,
    ) -> CudaResult<(PinnedHostBuffer<f32>, PinnedHostBuffer<u32>)> {
        let mut host_pack = Vec::with_capacity(
            inputs.out_col.len() + inputs.var_col.len() + inputs.mod_buf.len() + 5 * self.dims,
        );
        let slices: [(u64, &[f32]); 8] = [
            (scratch.pool.outcomes.cu_deviceptr(), inputs.out_col),
            (scratch.pool.variances.cu_deviceptr(), inputs.var_col),
            (scratch.pool.mods.cu_deviceptr(), inputs.mod_buf),
            (scratch.pool.weights.cu_deviceptr(), inputs.weights),
            (scratch.pool.center.cu_deviceptr(), inputs.center),
            (scratch.pool.scale.cu_deviceptr(), inputs.scale),
            (scratch.pool.lower.cu_deviceptr(), inputs.lower),
            (scratch.pool.upper.cu_deviceptr(), inputs.upper),
        ];
        let mut offsets = [0usize; 8];
        for (i, &(_, slice)) in slices.iter().enumerate() {
            offsets[i] = host_pack.len();
            host_pack.extend_from_slice(slice);
        }
        if host_pack.is_empty() {
            host_pack.push(0.0);
        }
        let staging = PinnedHostBuffer::from_slice(&self.runtime.context, &host_pack)
            .map_err(capture::cuda_error)?;
        let dirs_pinned = PinnedHostBuffer::from_slice(&self.runtime.context, inputs.dirs)
            .map_err(capture::cuda_error)?;
        let stream = &self.runtime.stream;
        unsafe {
            for (i, &(dst, slice)) in slices.iter().enumerate() {
                stage_slice(dst, &staging, offsets[i], slice.len(), stream)?;
            }
            cuda_core::simt::memory::memcpy_htod_async(
                scratch.pool.dirs.cu_deviceptr(),
                dirs_pinned.as_slice().as_ptr(),
                std::mem::size_of_val(dirs_pinned.as_slice()),
                stream.cu_stream(),
            )
            .map_err(capture::cuda_error)?;
        }
        Ok((staging, dirs_pinned))
    }

    fn scan_pool(
        &self,
        scratch: &mut CudaScratch,
        prep: &RoundPrep,
        cands: usize,
    ) -> CudaResult<()> {
        let stream = &self.runtime.stream;
        let total_lists = prep
            .dispatch
            .num_candidates
            .checked_mul(prep.dispatch.tiles)
            .ok_or("CUDA pool scan grid overflow")?;
        match prep.kind {
            PoolKind::Rows => {
                let launch = self
                    .runtime
                    .module
                    .prepare_poolscan(LaunchConfig1D::new(total_lists, dev::THREADS, 0))
                    .map_err(capture::cuda_error)?;
                self.runtime
                    .module
                    .poolscan(
                        stream,
                        &launch,
                        &self.rows,
                        &scratch.pool.weights,
                        &scratch.pool.center,
                        &scratch.pool.scale,
                        &scratch.pool.lower,
                        &scratch.pool.upper,
                        &scratch.pool.dirs,
                        &mut scratch.knn.distances_a,
                        &mut scratch.knn.indices_a,
                        prep.dispatch,
                    )
                    .map_err(capture::cuda_error)?;
            }
            PoolKind::Warps => {
                let launch = self
                    .runtime
                    .module
                    .prepare_poolwarp(LaunchConfig1D::new(total_lists, dev::THREADS, 0))
                    .map_err(capture::cuda_error)?;
                self.runtime
                    .module
                    .poolwarp(
                        stream,
                        &launch,
                        &self.rows,
                        &scratch.pool.weights,
                        &scratch.pool.center,
                        &scratch.pool.scale,
                        &scratch.pool.lower,
                        &scratch.pool.upper,
                        &scratch.pool.dirs,
                        &mut scratch.knn.distances_a,
                        &mut scratch.knn.indices_a,
                        prep.dispatch,
                    )
                    .map_err(capture::cuda_error)?;
            }
            PoolKind::Direct => return Ok(()),
        }
        let input_a =
            self.launch_merge(scratch, cands, prep.dispatch.tiles as usize, prep.scan_k)?;
        let score_blocks = capture::to_u32(cands, "pool candidates")?.div_ceil(dev::SCORE_THREADS);
        let score_launch = self
            .runtime
            .module
            .prepare_poolscore(LaunchConfig1D::new(score_blocks, dev::SCORE_THREADS, 0))
            .map_err(capture::cuda_error)?;
        let (dist_buf, idx_buf) = if input_a {
            (&scratch.knn.distances_a, &scratch.knn.indices_a)
        } else {
            (&scratch.knn.distances_b, &scratch.knn.indices_b)
        };
        self.runtime
            .module
            .poolscore(
                stream,
                &score_launch,
                dist_buf,
                idx_buf,
                &scratch.pool.outcomes,
                &scratch.pool.variances,
                &scratch.pool.mods,
                &mut scratch.pool.scores,
                &mut scratch.pool.means,
                &mut scratch.pool.errors,
                prep.header,
            )
            .map_err(capture::cuda_error)
    }

    fn pick_pool(
        &self,
        scratch: &mut CudaScratch,
        prep: &RoundPrep,
        selected_out: &mut DeviceBuffer<u32>,
        decisions_out: &mut DeviceBuffer<ArmDecision>,
        rows_out: &mut DeviceBuffer<f32>,
    ) -> CudaResult<()> {
        let stream = &self.runtime.stream;
        let pick_launch = self
            .runtime
            .module
            .prepare_poolpick(LaunchConfig1D::new(1, dev::THREADS, 0))
            .map_err(capture::cuda_error)?;
        self.runtime
            .module
            .poolpick(
                stream,
                &pick_launch,
                &scratch.pool.scores,
                &scratch.pool.means,
                &scratch.pool.errors,
                &mut scratch.pool.state,
                selected_out,
                decisions_out,
                prep.header,
            )
            .map_err(capture::cuda_error)?;

        let row_elems = prep
            .dispatch
            .num_arms
            .checked_mul(prep.dispatch.num_dim)
            .ok_or("CUDA winning row element overflow")?;
        let row_blocks = row_elems.div_ceil(dev::THREADS).max(1);
        let row_launch = self
            .runtime
            .module
            .prepare_poolrows(LaunchConfig1D::new(row_blocks, dev::THREADS, 0))
            .map_err(capture::cuda_error)?;
        self.runtime
            .module
            .poolrows(
                stream,
                &row_launch,
                selected_out,
                &scratch.pool.center,
                &scratch.pool.scale,
                &scratch.pool.lower,
                &scratch.pool.upper,
                &scratch.pool.dirs,
                rows_out,
                prep.dispatch,
            )
            .map_err(capture::cuda_error)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn propose_fenced(
        &self,
        scratch: &mut CudaScratch,
        round_plan: &RoundPlan,
        center: &[f32],
        outcomes: &[f32],
        variances: Option<&[f32]>,
        metrics: usize,
        incumbent: usize,
        mods_in: Option<&PoolModifiers>,
    ) -> CudaResult<FencedProposal> {
        let m_cnt = metrics.clamp(1, dev::MAX_METRICS);
        self.check_pool(round_plan, outcomes, variances, m_cnt)?;

        let weights = mods::eff_weights(self.dims, mods_in);
        let (c_vec, s_vec, lo_vec, hi_vec) = mods::region_box(round_plan, center, mods_in);
        let auto_local = plan::auto_scales(
            round_plan,
            &self.host_rows,
            self.row_count,
            &weights,
            mods_in,
        );
        let prep = plan::prepare_headers(
            round_plan,
            self.row_count,
            m_cnt,
            incumbent,
            variances.is_some(),
            mods_in,
            auto_local.as_deref(),
        )?;

        let out_col = mods::transpose_cols(outcomes, self.row_count, m_cnt);
        let var_col = variances
            .map(|v| mods::transpose_cols(v, self.row_count, m_cnt))
            .unwrap_or_default();
        let dir_slice: &[u32] = mods_in
            .and_then(|m| m.dirs.as_deref())
            .filter(|d| !d.is_empty())
            .unwrap_or(&[0_u32]);

        let cands = round_plan.num_candidates;
        let arms = round_plan.num_arms;
        let (score_arms, mean_cols) = plan::score_layout(&prep.header, arms, m_cnt);
        let stream = &self.runtime.stream;
        stream
            .context()
            .bind_to_thread()
            .map_err(capture::cuda_error)?;

        scratch.pool.ensure(
            stream,
            out_col.len().max(1),
            var_col.len().max(1),
            prep.mod_buf.len().max(1),
            self.dims,
            dir_slice.len().max(1),
            cands.saturating_mul(score_arms).max(1),
            cands.saturating_mul(mean_cols).max(1),
            cands.max(1),
        )?;
        if prep.kind != PoolKind::Direct {
            let lists = self.row_count.div_ceil(prep.tile_rows as usize).max(1);
            let partials = cands
                .checked_mul(lists)
                .and_then(|v| v.checked_mul(prep.scan_k))
                .ok_or("CUDA pool partial buffer overflow")?;
            scratch.knn.ensure(stream, 1, partials)?;
        }

        let (staging, dirs_pinned) = self.stage_pool(
            scratch,
            PoolInputs {
                out_col: &out_col,
                var_col: &var_col,
                mod_buf: &prep.mod_buf,
                weights: &weights,
                center: &c_vec,
                scale: &s_vec,
                lower: &lo_vec,
                upper: &hi_vec,
                dirs: dir_slice,
            },
        )?;

        let mut rows_out = DeviceBuffer::zeroed(stream, arms.saturating_mul(self.dims).max(1))
            .map_err(capture::cuda_error)?;
        let mut decisions_out =
            DeviceBuffer::zeroed(stream, arms.max(1)).map_err(capture::cuda_error)?;
        let mut selected_out =
            DeviceBuffer::zeroed(stream, arms.max(1)).map_err(capture::cuda_error)?;

        if prep.kind != PoolKind::Direct {
            self.scan_pool(scratch, &prep, cands)?;
        }
        self.pick_pool(
            scratch,
            &prep,
            &mut selected_out,
            &mut decisions_out,
            &mut rows_out,
        )?;

        let fence = capture::timing_event(stream)?;
        Ok(FencedProposal {
            rows: rows_out,
            decisions: decisions_out,
            selected: selected_out,
            fence,
            stream: Arc::clone(stream),
            _staging: staging,
            _dirs: dirs_pinned,
            synced: AtomicBool::new(false),
            num_arms: arms,
            num_dim: self.dims,
            kind: plan::plan_name(prep.kind),
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn propose_pool(
        &self,
        scratch: &mut CudaScratch,
        round_plan: &RoundPlan,
        center: &[f32],
        outcomes: &[f32],
        variances: Option<&[f32]>,
        metrics: usize,
        incumbent: usize,
        mods_in: Option<&PoolModifiers>,
    ) -> CudaResult<ProposalHost> {
        let fenced = self.propose_fenced(
            scratch, round_plan, center, outcomes, variances, metrics, incumbent, mods_in,
        )?;
        fenced.materialize(mods_in)
    }
}
