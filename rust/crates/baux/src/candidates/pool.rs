//! Stateless zero-materialization pull pools for candidate evaluation.

use baux::semantics::key::Key;
use baux::semantics::pool::{DelayedPool, cand_key, sobol_unit};
use ndarray::{Array2, ArrayView1};

use crate::error::ENNError;
use crate::optimizer_config::CandidateSampler;
use crate::proposal_distribution::CoordSystem;
use crate::scratch::AlignedBuffer;

use super::sobol::SobolStep;

/// Stateless pull-array interface over a `(num_candidates, num_dim)` candidate
/// pool.
pub trait PullPool: Sync {
    fn num_candidates(&self) -> usize;
    fn num_dim(&self) -> usize;

    /// Materialize candidate `cand` into `out[..num_dim]`.
    fn write_row(&self, cand: usize, out: &mut [f64]);

    /// Axis-aligned `(lower, upper)` box enclosing all candidates in this pool,
    /// when known.
    fn box_bounds(&self) -> Option<(&[f64], &[f64])> {
        None
    }

    /// Center vector when candidates are sparse coordinate perturbations around
    /// a shared center.
    fn sparse_center(&self) -> Option<&[f64]> {
        None
    }

    /// Pack perturbed `(dim_idx, new_val)` pairs for `cand` into caller
    /// scratch. Returns `Some(k_pert)` when all perturbations fit in
    /// `out_idx`, or `None` to fall back to dense `write_row` evaluation.
    fn pack_deltas(
        &self,
        _cand: usize,
        _out_idx: &mut [usize],
        _out_val: &mut [f64],
    ) -> Option<usize> {
        None
    }
}

impl PullPool for DelayedPool<'_> {
    #[inline(always)]
    fn num_candidates(&self) -> usize {
        DelayedPool::num_candidates(self)
    }

    #[inline(always)]
    fn num_dim(&self) -> usize {
        DelayedPool::num_dim(self)
    }

    #[inline]
    fn write_row(&self, cand: usize, out: &mut [f64]) {
        DelayedPool::write_row(self, cand, out);
    }

    #[inline]
    fn box_bounds(&self) -> Option<(&[f64], &[f64])> {
        DelayedPool::box_bounds(self)
    }

    #[inline]
    fn sparse_center(&self) -> Option<&[f64]> {
        match *self {
            Self::Raasp { center, .. } | Self::SobolMasked { center, .. } => Some(center),
            _ => None,
        }
    }

    #[inline]
    fn pack_deltas(
        &self,
        cand: usize,
        out_idx: &mut [usize],
        out_val: &mut [f64],
    ) -> Option<usize> {
        match *self {
            Self::Raasp {
                key,
                lower,
                upper,
                num_pert,
                ..
            } => baux::semantics::pool::raasp_pack(
                key, cand, lower, upper, num_pert, out_idx, out_val,
            ),
            Self::SobolMasked {
                key,
                center,
                num_pert,
                ..
            } => {
                let dim = center.len();
                let cap = out_idx.len().min(out_val.len());
                let key_c = cand_key(key, cand);
                let prob: f64 = baux::semantics::pool::raasp_prob(num_pert, dim);
                let mut k = 0usize;
                for j in 0..dim {
                    if baux::semantics::pool::raasp_perturbs(key_c, j, dim, prob) {
                        if k >= cap {
                            return None;
                        }
                        out_idx[k] = j;
                        out_val[k] = self.eval(cand, j);
                        k += 1;
                    }
                }
                Some(k)
            }
            _ => None,
        }
    }
}

/// Materialize ONLY the winning `indices` (`num_arms << num_candidates`) from a
/// [`PullPool`] into an `(indices.len(), num_dim)` `Array2<f64>`.
pub fn materialize_selected<P: PullPool + ?Sized>(pool: &P, indices: &[usize]) -> Array2<f64> {
    let d = pool.num_dim();
    let mut out = Array2::zeros((indices.len(), d));
    if d == 0 || indices.is_empty() {
        return out;
    }
    for (row_idx, &cand_idx) in indices.iter().enumerate() {
        let mut row = out.row_mut(row_idx);
        if let Some(slice) = row.as_slice_mut() {
            pool.write_row(cand_idx, slice);
        } else {
            let mut tmp = vec![0.0; d];
            pool.write_row(cand_idx, &mut tmp);
            row.assign(&ArrayView1::from(&tmp));
        }
    }
    out
}

/// Index-remapped [`PullPool`] view (used to exclude in-flight pending points
/// in multi-region search without materializing `(C, D)`).
pub struct RemappedPool<'a, P: PullPool + ?Sized> {
    inner: &'a P,
    kept_indices: Vec<usize>,
}

impl<'a, P: PullPool + ?Sized> RemappedPool<'a, P> {
    pub fn exclude_pending(
        inner: &'a P,
        pending: &Array2<f64>,
        min_arms: usize,
    ) -> Result<Self, ENNError> {
        let c = inner.num_candidates();
        let d = inner.num_dim();
        let mut row_buf = AlignedBuffer::with_capacity(d);
        row_buf.resize(d, 0.0);
        let mut kept = Vec::with_capacity(c);
        for cand in 0..c {
            inner.write_row(cand, &mut row_buf.slice_mut()[..d]);
            let cand_view = ArrayView1::from(&row_buf.as_slice()[..d]);
            if pending.rows().into_iter().all(|pt| pt != cand_view) {
                kept.push(cand);
            }
        }
        if kept.len() < min_arms {
            return Err(ENNError::InvalidParameter(
                "candidate pool has too few points distinct from pending evaluations".into(),
            ));
        }
        Ok(Self {
            inner,
            kept_indices: kept,
        })
    }
}

impl<P: PullPool + ?Sized> PullPool for RemappedPool<'_, P> {
    #[inline(always)]
    fn num_candidates(&self) -> usize {
        self.kept_indices.len()
    }

    #[inline(always)]
    fn num_dim(&self) -> usize {
        self.inner.num_dim()
    }

    #[inline]
    fn write_row(&self, cand: usize, out: &mut [f64]) {
        self.inner.write_row(self.kept_indices[cand], out);
    }

    #[inline]
    fn box_bounds(&self) -> Option<(&[f64], &[f64])> {
        self.inner.box_bounds()
    }

    #[inline]
    fn sparse_center(&self) -> Option<&[f64]> {
        self.inner.sparse_center()
    }

    #[inline]
    fn pack_deltas(
        &self,
        cand: usize,
        out_idx: &mut [usize],
        out_val: &mut [f64],
    ) -> Option<usize> {
        self.inner
            .pack_deltas(self.kept_indices[cand], out_idx, out_val)
    }
}

/// Stateless pull-array for non-Cartesian coordinate systems (`Spherical`,
/// `Polar`, `OriginSphere`) and tied coordinate groups (`tied_dims`).
pub struct StructuredPool<'a> {
    key: Key,
    center: &'a [f64],
    lower: &'a [f64],
    upper: &'a [f64],
    units: Vec<Vec<usize>>,
    num_candidates: usize,
    sampler: CandidateSampler,
    coord_system: CoordSystem,
    has_tied: bool,
    is_morbo: bool,
    num_pert: usize,
    sobol: Option<&'a SobolStep>,
}

impl PullPool for StructuredPool<'_> {
    #[inline(always)]
    fn num_candidates(&self) -> usize {
        self.num_candidates
    }

    #[inline(always)]
    fn num_dim(&self) -> usize {
        self.center.len()
    }

    fn write_row(&self, cand: usize, out: &mut [f64]) {
        let dim = self.center.len().min(out.len());
        out[..dim].copy_from_slice(&self.center[..dim]);
        if dim == 0 {
            return;
        }
        let rng = baux::semantics::random::prng(cand_key(self.key, cand).seed());
        let raasp = self.sampler == CandidateSampler::RAASP;
        let masked_sobol = self.is_morbo && self.sampler == CandidateSampler::Sobol;
        let (active, mut rng) = match crate::candidates_fast::select_units(
            self.units.len(),
            raasp,
            masked_sobol,
            self.num_pert,
            rng,
        ) {
            Ok(res) => res,
            Err(_) => return,
        };
        let sobol_fn = |d: usize| -> Option<f64> {
            match (self.sampler, self.sobol) {
                (CandidateSampler::Sobol, Some(step)) => Some(sobol_unit(
                    step.base_idx,
                    cand as u32,
                    d,
                    step.dirs.get(d),
                    step.key,
                    step.scramble,
                )),
                _ => None,
            }
        };
        let mut singletons = Vec::new();
        for u in active {
            if !self.has_tied || self.units[u].len() == 1 {
                singletons.extend_from_slice(&self.units[u]);
            } else {
                rng = crate::candidates_fast::perturb_slice(
                    &mut out[..dim],
                    self.center,
                    self.lower,
                    self.upper,
                    &self.units[u],
                    self.coord_system,
                    sobol_fn,
                    rng,
                );
            }
        }
        let _ = crate::candidates_fast::perturb_slice(
            &mut out[..dim],
            self.center,
            self.lower,
            self.upper,
            &singletons,
            self.coord_system,
            sobol_fn,
            rng,
        );
    }
}

/// Zero-materialization host candidate pool unifying `@spine`'s `#![no_std]`
/// [`DelayedPool`] with structured coordinate-system/tied-group evaluation.
pub enum HostPool<'a> {
    Delayed(DelayedPool<'a>),
    Structured(StructuredPool<'a>),
}

impl PullPool for HostPool<'_> {
    #[inline(always)]
    fn num_candidates(&self) -> usize {
        match self {
            Self::Delayed(p) => PullPool::num_candidates(p),
            Self::Structured(p) => p.num_candidates(),
        }
    }

    #[inline(always)]
    fn num_dim(&self) -> usize {
        match self {
            Self::Delayed(p) => PullPool::num_dim(p),
            Self::Structured(p) => p.num_dim(),
        }
    }

    #[inline]
    fn write_row(&self, cand: usize, out: &mut [f64]) {
        match self {
            Self::Delayed(p) => PullPool::write_row(p, cand, out),
            Self::Structured(p) => p.write_row(cand, out),
        }
    }

    #[inline]
    fn sparse_center(&self) -> Option<&[f64]> {
        match self {
            Self::Delayed(p) => p.sparse_center(),
            Self::Structured(_) => None,
        }
    }

    #[inline]
    fn pack_deltas(
        &self,
        cand: usize,
        out_idx: &mut [usize],
        out_val: &mut [f64],
    ) -> Option<usize> {
        match self {
            Self::Delayed(p) => p.pack_deltas(cand, out_idx, out_val),
            Self::Structured(_) => None,
        }
    }
}

/// Construct a zero-materialization [`HostPool`] without allocating a
/// `(num_candidates, num_dim)` matrix.
#[allow(clippy::too_many_arguments)]
pub fn build_pool<'a>(
    key: Key,
    center: &'a [f64],
    lower: &'a [f64],
    upper: &'a [f64],
    num_candidates: usize,
    sampler: CandidateSampler,
    coord_system: CoordSystem,
    tied_dims: &[Vec<usize>],
    is_morbo: bool,
    num_pert: usize,
    sobol: Option<&'a SobolStep>,
) -> Result<HostPool<'a>, ENNError> {
    if coord_system == CoordSystem::Cartesian && tied_dims.is_empty() {
        let pool = match sampler {
            CandidateSampler::RAASP => DelayedPool::Raasp {
                key,
                center,
                lower,
                upper,
                num_candidates,
                num_pert: num_pert.max(1).min(center.len().max(1)),
            },
            CandidateSampler::Sobol => match sobol {
                Some(step) if is_morbo => DelayedPool::SobolMasked {
                    key: key.fold(step.key.0).fold(step.key.1),
                    center,
                    lower,
                    upper,
                    dirs: &step.dirs,
                    base_idx: step.base_idx,
                    num_candidates,
                    num_pert: num_pert.max(1).min(center.len().max(1)),
                    scramble: step.scramble,
                },
                Some(step) => DelayedPool::Sobol {
                    key: step.key,
                    lower,
                    upper,
                    dirs: &step.dirs,
                    base_idx: step.base_idx,
                    num_candidates,
                    scramble: step.scramble,
                },
                None => DelayedPool::Uniform {
                    key,
                    lower,
                    upper,
                    num_candidates,
                },
            },
            CandidateSampler::Uniform => DelayedPool::Uniform {
                key,
                lower,
                upper,
                num_candidates,
            },
        };
        return Ok(HostPool::Delayed(pool));
    }

    let units = crate::candidates_fast::build_units(center.len(), tied_dims)?;
    Ok(HostPool::Structured(StructuredPool {
        key,
        center,
        lower,
        upper,
        units,
        num_candidates,
        sampler,
        coord_system,
        has_tied: !tied_dims.is_empty(),
        is_morbo,
        num_pert,
        sobol,
    }))
}
