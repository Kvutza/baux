//! Pure-Rust NVIDIA `tileiras` binary Tile IR assembler, audited `CUmodule`
//! loader, and single-allocation FBIP [`CudaArena`] backed by
//! `baux_opt::semantics::arena::ArenaPlan::solve_tlsf`.
//!
//! Zero C++ CUDA strings, zero `nvcc`, and zero `nvrtc`: binary `.tileir`
//! bytecode emitted by `::tileir::tileir` is assembled straight
//! to `.cubin` ELF via `tileiras` and verified through the CUDA driver's `0 B`
//! local-memory spill gate before execution.

mod arena;
mod audit;
mod bits;
mod check_belief;
mod check_elem;
mod check_flash;
mod check_gemm;
mod check_krig;
mod check_mhc;
mod check_sparse;
mod check_train;
mod dag;
mod fit_run;
mod launch;
mod module;
mod nvtx;
mod parity;
mod parity_ctx;
mod profile;
mod target;
mod tileiras;
mod train_cfg;

pub use arena::CudaArena;
pub use audit::run_audit;
pub(crate) use bits::{decode_bf16_bits, encode_bf16_bits, fill_vec};
pub use dag::CudaKernel;
pub use fit_run::run_ir_train;
pub use launch::CudaExec;
pub use module::TileModule;
pub(crate) use module::device_sm;
pub use parity::run_parity;
pub use profile::mhc_profile;
pub use target::Cuda;
pub use tileiras::{compile_cubin, find_tileiras, parse_versions, pick_version, probe_tileiras};
