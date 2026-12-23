//! Backend-agnostic FBIP control flow for Polar Express Muon and `MuonVs`.
//!
//! Metal 4 and CUDA-Oxide adapters implement [`MuonExec`] as thin launchers;
//! `muon` and `muon_vs` fix the kernel order (momentum, Frobenius norm, five
//! Polar Express steps, optional MeqMuon equilibration, weight update) once, so
//! both backends monomorphize to the same dispatch sequence with no allocation.

use super::{POLAR, Polynomial, Shape};

/// Device extents that bound a [`Shape`]; `fits` is the shared workspace check.
#[derive(Clone, Copy)]
pub struct Extents {
    pub elements: usize,
    pub gram: usize,
    pub groups: u32,
    pub batch: u32,
    pub row_rms: usize,
    pub col_rms: usize,
}

impl Extents {
    /// Extents a shape needs (`gram` is in elements of the wide Gram matrix).
    pub fn need(shape: Shape) -> Self {
        let wide = shape.wide();
        Self {
            elements: shape.elements(),
            gram: wide.rows as usize * wide.rows as usize * wide.batch as usize,
            groups: shape.norm_groups(),
            batch: shape.batch,
            row_rms: shape.row_rms(),
            col_rms: shape.col_rms(),
        }
    }

    /// Whether `self` fits inside the allocated extents `have`.
    pub fn fits(self, have: Self) -> bool {
        self.elements <= have.elements
            && self.gram <= have.gram
            && self.groups <= have.groups
            && self.batch <= have.batch
            && self.row_rms <= have.row_rms
            && self.col_rms <= have.col_rms
    }
}

/// Kernel launches; `from` indexes the ping-pong buffer holding the current
/// iterate and `dir` the buffer holding the final polar direction.
pub trait MuonExec: Sized {
    type Err;

    fn momentum(self) -> Result<Self, Self::Err>;
    fn norm(self) -> Result<Self, Self::Err>;
    fn gram(self, from: usize) -> Result<Self, Self::Err>;
    fn poly(self, p: &Polynomial) -> Result<Self, Self::Err>;
    fn stepx(self, from: usize, p: &Polynomial) -> Result<Self, Self::Err>;
    fn row_rms(self, dir: usize) -> Result<Self, Self::Err>;
    fn col_rms(self, dir: usize) -> Result<Self, Self::Err>;
    fn decide(self) -> Result<Self, Self::Err>;
    fn update(self, dir: usize, equilibrated: bool) -> Result<Self, Self::Err>;
    /// Buffer-visibility barrier between dependent launches (no-op on CUDA
    /// streams).
    #[must_use]
    fn fence(self) -> Self {
        self
    }
}

/// Frobenius normalization plus the five Polar Express iterations; returns the
/// updated executor and the index of the buffer holding the orthogonalized
/// direction.
fn polar<E: MuonExec>(e: E) -> Result<(E, usize), E::Err> {
    let mut e = e.norm()?.fence();
    for (index, p) in POLAR.iter().enumerate() {
        e = e
            .gram(index % 2)?
            .fence()
            .poly(p)?
            .fence()
            .stepx(index % 2, p)?
            .fence();
    }
    Ok((e, POLAR.len() % 2))
}

/// Momentum and five-step Polar Express direction without weight update;
/// returns the ping-pong buffer index holding the orthogonalized matrix.
pub fn polar_only<E: MuonExec>(e: E) -> Result<usize, E::Err> {
    let e = e.momentum()?.fence();
    let (_, dir) = polar(e)?;
    Ok(dir)
}

/// Momentum, polar direction, weight update.
pub fn muon<E: MuonExec>(e: E) -> Result<(), E::Err> {
    let e = e.momentum()?.fence();
    let (e, dir) = polar(e)?;
    let _ = e.update(dir, false)?;
    Ok(())
}

/// Variance-adaptive momentum, polar direction, MeqMuon row/column
/// equilibration, equilibrated weight update.
pub fn muon_vs<E: MuonExec>(e: E) -> Result<(), E::Err> {
    let e = e.momentum()?.fence();
    let (e, dir) = polar(e)?;
    let _ = e
        .row_rms(dir)?
        .col_rms(dir)?
        .fence()
        .decide()?
        .fence()
        .update(dir, true)?;
    Ok(())
}
