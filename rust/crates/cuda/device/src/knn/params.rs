use crate::THREADS;

pub const KNN_K: usize = 128;
pub const POST_MAX_K: usize = 1024;
pub const KNN_THREADS: u32 = THREADS;
pub const KNN_WARPS: u32 = THREADS / 32;
pub const CAND_TILE: usize = 512;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct KnnParams {
    pub rows: u32,
    pub dims: u32,
    pub queries: u32,
    pub lists: u32,
    pub neighbors: u32,
    pub pad0: u32,
    pub pad1: u32,
    pub pad2: u32,
}

// SAFETY: KnnParams is repr(C) and contains only DeviceCopy scalars.
unsafe impl cuda_core::DeviceCopy for KnnParams {}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct MergeParams {
    pub queries: u32,
    pub input_lists: u32,
    pub output_lists: u32,
    pub neighbors: u32,
}

// SAFETY: MergeParams is repr(C) and contains only DeviceCopy scalars.
unsafe impl cuda_core::DeviceCopy for MergeParams {}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PosteriorParams {
    pub queries: u32,
    pub input_k: u32,
    pub used_k: u32,
    pub skip: u32,
    pub metrics: u32,
    pub epistemic_scale: f32,
    pub aleatoric_scale: f32,
    pub epsilon: f32,
}

// SAFETY: PosteriorParams is repr(C) and contains only DeviceCopy scalars.
unsafe impl cuda_core::DeviceCopy for PosteriorParams {}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct WeightedParams {
    pub queries: u32,
    pub input_k: u32,
    pub used_k: u32,
    pub skip: u32,
    pub metrics: u32,
    pub has_yvar: u32,
    pub observation_noise: u32,
    pub pad: u32,
    pub epistemic_scale: f32,
    pub aleatoric_scale: f32,
    pub epsilon: f32,
    pub padf: f32,
    pub scales: u64,
}

// SAFETY: WeightedParams is repr(C) and contains only DeviceCopy scalars.
unsafe impl cuda_core::DeviceCopy for WeightedParams {}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct BatchParams {
    pub queries: u32,
    pub input_k: u32,
    pub metrics: u32,
    pub param_count: u32,
    pub has_yvar: u32,
    pub observation_noise: u32,
    pub pad0: u32,
    pub pad1: u32,
    pub epsilon: f32,
    pub padf0: f32,
    pub padf1: f32,
    pub padf2: f32,
}

// SAFETY: BatchParams is repr(C) and contains only DeviceCopy scalars.
unsafe impl cuda_core::DeviceCopy for BatchParams {}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct BatchValue {
    pub used_k: u32,
    pub skip: u32,
    pub epistemic_scale: f32,
    pub aleatoric_scale: f32,
}

// SAFETY: BatchValue is repr(C) and contains only DeviceCopy scalars.
unsafe impl cuda_core::DeviceCopy for BatchValue {}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct DrawParams {
    pub queries: u32,
    pub neighbors: u32,
    pub metrics: u32,
    pub seed_count: u32,
}

// SAFETY: DrawParams is repr(C) and contains only DeviceCopy scalars.
unsafe impl cuda_core::DeviceCopy for DrawParams {}
