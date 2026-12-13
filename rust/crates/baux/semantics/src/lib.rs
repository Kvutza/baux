//! Mathematical and execution semantics shared by every baux adapter.
//!
//! No backend owns these types. Schedules describe implementations, not proofs
//! of numerical equivalence. Core proposal (`pool`), surrogate (`neighbor`,
//! `optimizer::surrogate`), trust-region (`optimizer::trust_region`), MORBO
//! (`morbo`), warp (`ybounds`), manifold (`affine`, `categorical`, `stiefel`),
//! scalar (`real::Real`), and GPU layout (`abi`) primitives compile cleanly on
//! `cuda-device`, Metal, CPU, and Charon/Aeneas slices.

extern crate alloc;
extern crate self as baux;

pub use crate as semantics;

#[cfg(feature = "cuda-host")]
pub use baux_cuda_device::semantics::{
    abi, affine, autotune, categorical, context, float, gaussian, key, mhc4, morbo, muon, neighbor,
    numerical, pool, proposal, random, real, recurrence, shape, stiefel, ybounds,
};

#[cfg(not(feature = "cuda-host"))]
pub mod abi;
#[cfg(not(feature = "cuda-host"))]
pub mod affine;
#[cfg(not(feature = "cuda-host"))]
pub mod autotune;
#[cfg(not(feature = "cuda-host"))]
pub mod categorical;
#[cfg(not(feature = "cuda-host"))]
pub mod context;
#[cfg(not(feature = "cuda-host"))]
pub mod float;
#[cfg(not(feature = "cuda-host"))]
pub mod gaussian;
#[cfg(not(feature = "cuda-host"))]
pub mod key;
#[cfg(not(feature = "cuda-host"))]
pub mod mhc4;
#[cfg(not(feature = "cuda-host"))]
pub mod morbo;
#[cfg(not(feature = "cuda-host"))]
pub mod muon;
#[cfg(not(feature = "cuda-host"))]
pub mod neighbor;
#[cfg(not(feature = "cuda-host"))]
pub mod numerical;
#[cfg(not(feature = "cuda-host"))]
pub mod pool;
#[cfg(not(feature = "cuda-host"))]
pub mod proposal;
#[cfg(not(feature = "cuda-host"))]
pub mod random;
#[cfg(not(feature = "cuda-host"))]
pub mod real;
#[cfg(not(feature = "cuda-host"))]
pub mod recurrence;
#[cfg(not(feature = "cuda-host"))]
pub mod shape;
#[cfg(not(feature = "cuda-host"))]
pub mod stiefel;
#[cfg(not(feature = "cuda-host"))]
pub mod ybounds;

pub use real::Real;

pub mod optimizer;
pub use optimizer::*;

#[cfg(not(feature = "cuda-device"))]
pub mod arena;
#[cfg(not(feature = "cuda-device"))]
pub mod bayes_op;
#[cfg(not(feature = "cuda-device"))]
pub mod compute;
#[cfg(not(feature = "cuda-device"))]
pub mod cut;
#[cfg(not(feature = "cuda-device"))]
pub mod dispatch;
#[cfg(not(feature = "cuda-device"))]
pub mod graph;
#[cfg(not(feature = "cuda-device"))]
pub mod half;
#[cfg(not(feature = "cuda-device"))]
pub mod hazard;
#[cfg(not(feature = "cuda-device"))]
pub mod hnet;
#[cfg(not(feature = "cuda-device"))]
pub mod kernel;
#[cfg(not(feature = "cuda-device"))]
pub mod memory;
#[cfg(not(feature = "cuda-device"))]
pub mod model;
#[cfg(not(feature = "cuda-device"))]
pub mod profile;
#[cfg(not(feature = "cuda-device"))]
pub mod schedule;
#[cfg(not(feature = "cuda-device"))]
pub mod tensor;
