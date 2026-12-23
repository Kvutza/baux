//! Forwarding inherent accessors and online codomain refresh for
//! `ENNSurrogate`.

use ndarray::{Array1, Array2, Array3, ArrayView2};

use crate::error::ENNError;
use crate::hash::Prng;
use crate::model::ENN;
use crate::params::{ENNParams, PosteriorFlags};
use crate::surrogate_api::{BoxedSurrogate, Surrogate, SurrogatePrediction};
use crate::traits::PosteriorComputation;

use super::ENNSurrogate;

impl ENNSurrogate {
    pub fn predict(&self, x: &ArrayView2<f64>) -> Result<SurrogatePrediction, ENNError> {
        <Self as Surrogate>::predict(self, x)
    }

    pub fn sample(
        &self,
        x: &ArrayView2<f64>,
        num_samples: usize,
        rng: Prng,
    ) -> Result<(Array3<f64>, Prng), ENNError> {
        <Self as Surrogate>::sample(self, x, num_samples, rng)
    }

    pub fn observation_count(&self) -> Option<usize> {
        <Self as Surrogate>::observation_count(self)
    }

    pub fn x_slice(&self, idx: usize) -> Result<std::borrow::Cow<'_, [f64]>, ENNError> {
        <Self as Surrogate>::x_slice(self, idx)
    }

    pub fn y_slice(&self, idx: usize) -> Result<std::borrow::Cow<'_, [f64]>, ENNError> {
        <Self as Surrogate>::y_slice(self, idx)
    }

    pub fn x_row(&self, idx: usize) -> Result<Array1<f64>, ENNError> {
        <Self as Surrogate>::x_row(self, idx)
    }

    pub fn y_row(&self, idx: usize) -> Result<Array1<f64>, ENNError> {
        <Self as Surrogate>::y_row(self, idx)
    }

    pub fn observations_y(&self) -> Result<Option<Array2<f64>>, ENNError> {
        <Self as Surrogate>::observations_y(self)
    }

    pub fn observations_x(&self) -> Result<Option<Array2<f64>>, ENNError> {
        <Self as Surrogate>::observations_x(self)
    }

    pub fn lengthscales(&self) -> Option<Array1<f64>> {
        <Self as Surrogate>::lengthscales(self)
    }

    pub fn y_bounds(&self) -> Option<&Array2<f64>> {
        <Self as Surrogate>::y_bounds(self)
    }

    pub fn schedule_flush(&self) -> Result<(), ENNError> {
        <Self as Surrogate>::schedule_flush(self)
    }

    pub fn wait_flush(&self) -> Result<(), ENNError> {
        <Self as Surrogate>::wait_flush(self)
    }

    pub fn release_pages(&self) -> Result<(), ENNError> {
        <Self as Surrogate>::release_pages(self)
    }

    pub fn clone_box(&self) -> Result<BoxedSurrogate, ENNError> {
        <Self as Surrogate>::clone_box(self)
    }
}

pub(super) fn refresh_codomain(
    mut model: ENN,
    params: &ENNParams,
    stiefel_rank: Option<usize>,
    calibrate_alpha: Option<f64>,
) -> Result<ENN, ENNError> {
    let n = model.num_obs();
    let m = model.num_metrics();
    if let Some(rank) = stiefel_rank
        && n >= 2
        && rank >= 1
        && rank <= m
    {
        let ids: Vec<usize> = (0..n).collect();
        let (_, y, _) = model.natural_rows(&ids)?;
        let ys = y.as_standard_layout();
        if let Ok(st) = baux::semantics::stiefel::Stiefel::from_cov(
            ys.as_slice().expect("standard layout"),
            n,
            m,
            rank,
        ) {
            model.stiefel = Some(std::sync::Arc::new(st.with_count(n)));
        }
    }
    if let Some(alpha) = calibrate_alpha
        && n >= 4
    {
        let ids: Vec<usize> = (0..n).collect();
        let (x, y, _) = model.natural_rows(&ids)?;
        model.affine = None;
        let flags = PosteriorFlags::new().exclude_nearest(true);
        let loo = <ENN as PosteriorComputation>::posterior(&model, &x.view(), params, &flags)?;
        let mu_2d = loo
            .mu
            .into_dimensionality::<ndarray::Ix2>()
            .map_err(|e| ENNError::InvalidParameter(e.to_string()))?;
        let se_2d = loo
            .se
            .into_dimensionality::<ndarray::Ix2>()
            .map_err(|e| ENNError::InvalidParameter(e.to_string()))?;
        let f_mu = mu_2d.as_standard_layout();
        let f_se = se_2d.as_standard_layout();
        let f_y = y.as_standard_layout();
        let mu_s = f_mu.as_slice().expect("standard layout");
        let se_s = f_se.as_slice().expect("standard layout");
        let y_s = f_y.as_slice().expect("standard layout");
        if let Ok(mut aff) = baux::semantics::affine::Affine::fit_wls(mu_s, y_s, se_s, n, m) {
            if alpha > 0.0
                && alpha < 1.0
                && let Ok(c) = aff.conformal_scale(mu_s, y_s, se_s, n, m, alpha)
            {
                aff.c = c;
            }
            model.affine = Some(std::sync::Arc::new(aff));
        }
    }
    Ok(model)
}
