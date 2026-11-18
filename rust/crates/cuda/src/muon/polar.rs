use crate::{CudaResult, cuda_error};
use baux_cuda_device::muon::spec::exec::{self, Extents, MuonExec};
use baux_cuda_device::muon::{Polynomial, Shape, Step, updates};
use cuda_core::{CudaStream, DeviceBuffer, LaunchConfig1D};

macro_rules! run {
    ($module:expr, $prepare:ident, $kernel:ident, $grid:expr, $stream:expr $(, $arg:expr)*) => {{
        let launch = $module.$prepare($grid).map_err(cuda_error)?;
        $module.$kernel($stream, &launch $(, $arg)*).map_err(cuda_error)
    }};
}
pub(super) use run;

pub(super) fn vec_cfg(count: usize) -> LaunchConfig1D {
    LaunchConfig1D::new((count as u32).div_ceil(1024), 256, 0)
}

pub(super) fn blocks_cfg(blocks: u32, threads: u32) -> LaunchConfig1D {
    LaunchConfig1D::new(blocks, threads, 0)
}

pub struct Workspace {
    capacity: Shape,
    kernels: updates::LoadedModule,
    x: [DeviceBuffer<u16>; 2],
    gram: DeviceBuffer<u16>,
    polynomial: DeviceBuffer<u16>,
    partials: DeviceBuffer<f32>,
    norms: DeviceBuffer<f32>,
    row_rms: DeviceBuffer<f32>,
    col_rms: DeviceBuffer<f32>,
    axis_flags: DeviceBuffer<u32>,
}

impl Workspace {
    pub fn new(stream: &CudaStream, capacity: Shape) -> CudaResult<Self> {
        let capacity = Shape::new(capacity.rows, capacity.cols, capacity.batch)?;
        let count = capacity.elements();
        let wide = capacity.wide();
        let gram = wide.rows as usize * wide.rows as usize * wide.batch as usize;
        // SAFETY: generated bindings load their own embedded device module.
        let kernels = unsafe { updates::load(stream.context()) }.map_err(cuda_error)?;
        Ok(Self {
            capacity,
            kernels,
            x: [
                DeviceBuffer::zeroed(stream, count).map_err(cuda_error)?,
                DeviceBuffer::zeroed(stream, count).map_err(cuda_error)?,
            ],
            gram: DeviceBuffer::zeroed(stream, gram).map_err(cuda_error)?,
            polynomial: DeviceBuffer::zeroed(stream, gram).map_err(cuda_error)?,
            partials: DeviceBuffer::zeroed(stream, capacity.norm_groups() as usize)
                .map_err(cuda_error)?,
            norms: DeviceBuffer::zeroed(stream, capacity.batch as usize).map_err(cuda_error)?,
            row_rms: DeviceBuffer::zeroed(stream, capacity.row_rms()).map_err(cuda_error)?,
            col_rms: DeviceBuffer::zeroed(stream, capacity.col_rms()).map_err(cuda_error)?,
            axis_flags: DeviceBuffer::zeroed(stream, capacity.batch as usize)
                .map_err(cuda_error)?,
        })
    }

    fn validate(&self, stream: &CudaStream, shape: Shape) -> CudaResult<()> {
        let have = Extents {
            gram: self.gram.len(),
            row_rms: self.row_rms.len(),
            col_rms: self.col_rms.len(),
            ..Extents::need(self.capacity)
        };
        if !Extents::need(shape).fits(have)
            || !std::sync::Arc::ptr_eq(self.gram.context(), stream.context())
        {
            return Err("Muon workspace capacity or context mismatch".into());
        }
        Ok(())
    }

    pub fn bytes(&self) -> usize {
        self.x.iter().map(|b| b.len() * 2).sum::<usize>()
            + self.gram.len() * 2
            + self.polynomial.len() * 2
            + self.partials.len() * 4
            + self.norms.len() * 4
            + self.row_rms.len() * 4
            + self.col_rms.len() * 4
            + self.axis_flags.len() * 4
    }
}

pub struct Muon {
    shape: Shape,
    master: DeviceBuffer<f32>,
    momentum: DeviceBuffer<f32>,
    weights: u64,
}

impl Muon {
    pub fn new(
        stream: &CudaStream,
        workspace: &Workspace,
        shape: Shape,
        weights: &DeviceBuffer<u16>,
    ) -> CudaResult<Self> {
        let shape = Shape::new(shape.rows, shape.cols, shape.batch)?;
        workspace.validate(stream, shape)?;
        let count = shape.elements();
        if weights.len() != count || !std::sync::Arc::ptr_eq(weights.context(), stream.context()) {
            return Err("Muon weight extent or context mismatch".into());
        }
        let mut master = DeviceBuffer::zeroed(stream, count).map_err(cuda_error)?;
        let mut momentum = DeviceBuffer::zeroed(stream, count).map_err(cuda_error)?;
        run!(
            workspace.kernels,
            prepare_init,
            init,
            vec_cfg(count),
            stream,
            weights,
            &mut master,
            &mut momentum,
            count as u32
        )?;
        Ok(Self {
            shape,
            master,
            momentum,
            weights: weights.cu_deviceptr(),
        })
    }

    /// Consume FP32 gradients after every recurrent contribution has been
    /// summed. Scratch is reused across banks; no host copies or
    /// synchronization here.
    pub fn step(
        &mut self,
        stream: &CudaStream,
        workspace: &mut Workspace,
        weights: &mut DeviceBuffer<u16>,
        gradient: &mut DeviceBuffer<f32>,
        step: Step,
    ) -> CudaResult<()> {
        step.validate()?;
        workspace.validate(stream, self.shape)?;
        let count = self.shape.elements();
        if weights.cu_deviceptr() != self.weights
            || weights.len() != count
            || gradient.len() != count
            || !std::sync::Arc::ptr_eq(self.master.context(), stream.context())
            || !std::sync::Arc::ptr_eq(gradient.context(), stream.context())
        {
            return Err("Muon binding, gradient extent, or context mismatch".into());
        }
        let step = step.muon_scaled(self.shape);
        exec::muon(Pass {
            stream,
            ws: workspace,
            gradient,
            weights,
            master: &mut self.master,
            momentum: &mut self.momentum,
            variance: None,
            shape: self.shape,
            step,
        })
    }

    pub fn state_bytes(&self) -> usize {
        self.master.len() * 4 + self.momentum.len() * 4
    }
}

/// Variance-Adaptive Matrix-Equilibrated Muon (`Muon-VS`, arXiv:2601.14603 +
/// `MeqMuon` adaptive row/col equilibration, arXiv:2609.35701).
pub struct MuonVs {
    shape: Shape,
    master: DeviceBuffer<f32>,
    momentum: DeviceBuffer<f32>,
    variance: DeviceBuffer<f32>,
    weights: u64,
    updates: u32,
}

impl MuonVs {
    pub fn new(
        stream: &CudaStream,
        workspace: &Workspace,
        shape: Shape,
        weights: &DeviceBuffer<u16>,
    ) -> CudaResult<Self> {
        let shape = Shape::new(shape.rows, shape.cols, shape.batch)?;
        workspace.validate(stream, shape)?;
        let count = shape.elements();
        if weights.len() != count || !std::sync::Arc::ptr_eq(weights.context(), stream.context()) {
            return Err("MuonVs weight extent or context mismatch".into());
        }
        let mut master = DeviceBuffer::zeroed(stream, count).map_err(cuda_error)?;
        let mut momentum = DeviceBuffer::zeroed(stream, count).map_err(cuda_error)?;
        let mut variance = DeviceBuffer::zeroed(stream, count).map_err(cuda_error)?;
        run!(
            workspace.kernels,
            prepare_adam_init,
            adam_init,
            vec_cfg(count),
            stream,
            weights,
            &mut master,
            &mut momentum,
            &mut variance,
            count as u32
        )?;
        Ok(Self {
            shape,
            master,
            momentum,
            variance,
            weights: weights.cu_deviceptr(),
            updates: 0,
        })
    }

    pub fn step(
        &mut self,
        stream: &CudaStream,
        workspace: &mut Workspace,
        weights: &mut DeviceBuffer<u16>,
        gradient: &mut DeviceBuffer<f32>,
        step: Step,
    ) -> CudaResult<()> {
        let next = self
            .updates
            .checked_add(1)
            .ok_or("Muon-VS update count overflow")?;
        let step = step.variance_step(next)?.equilibrated();
        workspace.validate(stream, self.shape)?;
        let count = self.shape.elements();
        if weights.cu_deviceptr() != self.weights
            || weights.len() != count
            || gradient.len() != count
            || !std::sync::Arc::ptr_eq(self.master.context(), stream.context())
            || !std::sync::Arc::ptr_eq(gradient.context(), stream.context())
        {
            return Err("MuonVs binding, gradient extent, or context mismatch".into());
        }
        exec::muon_vs(Pass {
            stream,
            ws: workspace,
            gradient,
            weights,
            master: &mut self.master,
            momentum: &mut self.momentum,
            variance: Some(&mut self.variance),
            shape: self.shape,
            step,
        })?;
        self.updates = next;
        Ok(())
    }

    pub fn state_bytes(&self) -> usize {
        self.master.len() * 4 + self.momentum.len() * 4 + self.variance.len() * 4
    }
}

/// One bank launched through the shared `exec` control flow.
struct Pass<'a> {
    stream: &'a CudaStream,
    ws: &'a mut Workspace,
    gradient: &'a mut DeviceBuffer<f32>,
    weights: &'a mut DeviceBuffer<u16>,
    master: &'a mut DeviceBuffer<f32>,
    momentum: &'a mut DeviceBuffer<f32>,
    variance: Option<&'a mut DeviceBuffer<f32>>,
    shape: Shape,
    step: Step,
}

impl Pass<'_> {
    fn tiles(&self) -> u32 {
        self.shape.rows.div_ceil(16) * self.shape.cols.div_ceil(16) * self.shape.batch
    }
}

impl MuonExec for Pass<'_> {
    type Err = String;

    fn momentum(mut self) -> CudaResult<Self> {
        let (stream, ws, shape, step) = (self.stream, &mut *self.ws, self.shape, self.step);
        let grid = blocks_cfg(shape.norm_groups(), 256);
        if let Some(variance) = self.variance.as_deref_mut() {
            run!(
                ws.kernels,
                prepare_vs_momentum,
                vs_momentum,
                grid,
                stream,
                &mut *self.gradient,
                &mut *self.momentum,
                variance,
                &mut ws.partials,
                shape,
                step
            )?;
        } else {
            run!(
                ws.kernels,
                prepare_momentum,
                momentum,
                grid,
                stream,
                &mut *self.gradient,
                &mut *self.momentum,
                &mut ws.partials,
                shape,
                step
            )?;
        }
        Ok(self)
    }

    fn norm(self) -> CudaResult<Self> {
        let tiles = self.tiles();
        let (stream, ws, shape, step) = (self.stream, &mut *self.ws, self.shape, self.step);
        run!(
            ws.kernels,
            prepare_norm,
            norm,
            blocks_cfg(shape.batch, 256),
            stream,
            &ws.partials,
            &mut ws.norms,
            shape,
            step
        )?;
        if shape.rows > shape.cols {
            run!(
                ws.kernels,
                prepare_norm_tall,
                norm_tall,
                blocks_cfg(tiles, 256),
                stream,
                &*self.gradient,
                &ws.norms,
                &mut ws.x[0],
                shape
            )?;
        } else {
            let blocks = (shape.rows * shape.cols).div_ceil(1024) * shape.batch;
            run!(
                ws.kernels,
                prepare_norm_wide,
                norm_wide,
                blocks_cfg(blocks, 256),
                stream,
                &*self.gradient,
                &ws.norms,
                &mut ws.x[0],
                shape
            )?;
        }
        Ok(self)
    }

    fn gram(self, from: usize) -> CudaResult<Self> {
        let (stream, ws, wide) = (self.stream, &mut *self.ws, self.shape.wide());
        let blocks = wide.tri_tiles(32) * wide.batch;
        run!(
            ws.kernels,
            prepare_gram,
            gram,
            blocks_cfg(blocks, 128),
            stream,
            &ws.x[from],
            &mut ws.gram,
            wide
        )?;
        Ok(self)
    }

    fn poly(self, p: &Polynomial) -> CudaResult<Self> {
        let (stream, ws, wide) = (self.stream, &mut *self.ws, self.shape.wide());
        let blocks = wide.tri_tiles(32) * wide.batch;
        run!(
            ws.kernels,
            prepare_poly,
            poly,
            blocks_cfg(blocks, 128),
            stream,
            &ws.gram,
            &mut ws.polynomial,
            wide,
            *p
        )?;
        Ok(self)
    }

    fn stepx(self, from: usize, p: &Polynomial) -> CudaResult<Self> {
        let (stream, ws, wide) = (self.stream, &mut *self.ws, self.shape.wide());
        let blocks = wide.rows.div_ceil(32) * wide.cols.div_ceil(32) * wide.batch;
        let (a, b) = ws.x.split_at_mut(1);
        let (x, next) = if from == 0 {
            (&a[0], &mut b[0])
        } else {
            (&b[0], &mut a[0])
        };
        run!(
            ws.kernels,
            prepare_stepx,
            stepx,
            blocks_cfg(blocks, 128),
            stream,
            &ws.polynomial,
            x,
            next,
            wide,
            *p
        )?;
        Ok(self)
    }

    fn row_rms(self, dir: usize) -> CudaResult<Self> {
        let (stream, ws, wide) = (self.stream, &mut *self.ws, self.shape.wide());
        run!(
            ws.kernels,
            prepare_meq_row_rms,
            meq_row_rms,
            blocks_cfg(wide.rows.div_ceil(8) * wide.batch, 256),
            stream,
            &ws.x[dir],
            &mut ws.row_rms,
            wide
        )?;
        Ok(self)
    }

    fn col_rms(self, dir: usize) -> CudaResult<Self> {
        let (stream, ws, wide) = (self.stream, &mut *self.ws, self.shape.wide());
        run!(
            ws.kernels,
            prepare_meq_col_rms,
            meq_col_rms,
            blocks_cfg(wide.cols.div_ceil(256) * wide.batch, 256),
            stream,
            &ws.x[dir],
            &mut ws.col_rms,
            wide
        )?;
        Ok(self)
    }

    fn decide(self) -> CudaResult<Self> {
        let (stream, ws, shape) = (self.stream, &mut *self.ws, self.shape);
        run!(
            ws.kernels,
            prepare_meq_decide,
            meq_decide,
            blocks_cfg(shape.batch, 256),
            stream,
            &mut ws.row_rms,
            &mut ws.col_rms,
            &mut ws.axis_flags,
            shape
        )?;
        Ok(self)
    }

    fn update(self, dir: usize, equilibrated: bool) -> CudaResult<Self> {
        let tiles = self.tiles();
        let (stream, ws, shape, step) = (self.stream, &mut *self.ws, self.shape, self.step);
        let direction = &ws.x[dir];
        let tall = shape.rows > shape.cols;
        let count = shape.elements();
        match (equilibrated, tall) {
            (false, true) => run!(
                ws.kernels,
                prepare_upd_tall,
                upd_tall,
                blocks_cfg(tiles, 256),
                stream,
                direction,
                &mut *self.master,
                &mut *self.weights,
                shape,
                step
            )?,
            (false, false) => run!(
                ws.kernels,
                prepare_upd_wide,
                upd_wide,
                vec_cfg(count),
                stream,
                direction,
                &mut *self.master,
                &mut *self.weights,
                count as u32,
                step
            )?,
            (true, true) => run!(
                ws.kernels,
                prepare_vs_upd_tall,
                vs_upd_tall,
                blocks_cfg(tiles, 256),
                stream,
                direction,
                &ws.row_rms,
                &ws.col_rms,
                &ws.axis_flags,
                &mut *self.master,
                &mut *self.weights,
                shape,
                step
            )?,
            (true, false) => run!(
                ws.kernels,
                prepare_vs_upd_wide,
                vs_upd_wide,
                blocks_cfg((shape.rows * shape.cols).div_ceil(256) * shape.batch, 256),
                stream,
                direction,
                &ws.row_rms,
                &ws.col_rms,
                &ws.axis_flags,
                &mut *self.master,
                &mut *self.weights,
                shape,
                step
            )?,
        }
        Ok(self)
    }
}
