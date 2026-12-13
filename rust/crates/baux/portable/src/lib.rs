//! Compiled device execution shared by Rust, Python and OxCaml.
//!
//! IREE, TVM and PJRT own device code and allocations. This facade re-exports
//! session lifetime, typed buffer contracts and the serial asynchronous queue.
//! Reference: <https://iree.dev/reference/bindings/c-api/#runtime-api>.

mod dl;
mod interop;
#[cfg(test)]
mod ir_hlo;
#[cfg(test)]
mod lean_parity;
mod pending;
mod pjrt;
mod raw;
mod sacexec;
mod session;
mod tensor_layout;
mod tvm;

pub use sacexec::{SacExec, SacStats};
pub use session::{Buffer, Executable};
pub use tensor_layout::{DTYPES, Result, Tensor};
pub use tvm::{TvmExecutable, TvmFfiVersion, TvmFunction, TvmModule, TvmTensor};

pub type Pending<T = Buffer> = pending::Pending<T>;
