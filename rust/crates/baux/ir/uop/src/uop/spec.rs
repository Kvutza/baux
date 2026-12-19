//! Backend-independent kernel specification (`KernelSpec`) and multi-kernel
//! program container (`Program`).

use alloc::string::String;
use alloc::vec::Vec;

use super::pattern::Pattern;
use super::scalar::{BufParam, ScalarParam};
use super::sched::TileSchedule;

/// Complete, backend-independent kernel specification.
#[derive(Clone, Debug, PartialEq)]
pub struct KernelSpec {
    pub name: &'static str,
    pub dims: Vec<&'static str>,
    pub bufs: Vec<BufParam>,
    pub scalars: Vec<ScalarParam>,
    pub schedule: TileSchedule,
    pub pattern: Pattern,
}

/// A multi-kernel backend-independent program (pure FBIP value).
#[derive(Clone, Debug, PartialEq)]
pub struct Program {
    pub name: &'static str,
    pub kernels: Vec<KernelSpec>,
}

impl Program {
    pub fn new(name: &'static str) -> Self {
        Self {
            name,
            kernels: Vec::new(),
        }
    }

    #[must_use]
    pub fn with_kernel(mut self, spec: KernelSpec) -> Self {
        self.kernels.push(spec);
        self
    }

    pub fn validate(&self) -> Result<(), String> {
        for k in &self.kernels {
            k.validate()?;
        }
        Ok(())
    }
}
