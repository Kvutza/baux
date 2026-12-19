//! `Surrogate` trait implementation for `ENNSurrogate`.

use ndarray::{Array1, Array2, Array3, ArrayView2};

use crate::error::ENNError;
use crate::hash::Prng;
use crate::model::ENN;
use crate::params::PosteriorFlags;
use crate::surrogate_api::{BoxedSurrogate, Surrogate, SurrogatePrediction};
use crate::traits::PosteriorComputation;

use super::ENNSurrogate;

impl Surrogate for ENNSurrogate {
    fn with_fit(
        mut self: Box<Self>,
        x: &ArrayView2<f64>,
        y: &ArrayView2<f64>,
        yvar: Option<&ArrayView2<f64>>,
        rng: Prng,
    ) -> Result<(BoxedSurrogate, Prng), ENNError> {
        let rng = self.fit_mut(x, y, yvar, rng)?;
        Ok((self, rng))
    }

    fn with_append(
        mut self: Box<Self>,
        x_new: &ArrayView2<f64>,
        y_new: &ArrayView2<f64>,
        yvar_new: Option<&ArrayView2<f64>>,
        rng: Prng,
    ) -> Result<(BoxedSurrogate, Prng), ENNError> {
        let rng = self.append_mut(x_new, y_new, yvar_new, rng)?;
        Ok((self, rng))
    }

    fn cleared(mut self: Box<Self>) -> Result<BoxedSurrogate, ENNError> {
        self.clear_mut()?;
        Ok(self)
    }

    fn with_thawed(
        mut self: Box<Self>,
        bytes: &[u8],
        pos: &mut usize,
    ) -> Result<BoxedSurrogate, ENNError> {
        self.thaw_mut(bytes, pos)?;
        Ok(self)
    }

    fn fitted_metrics(&self) -> Option<usize> {
        self.model.as_ref().map(|m| m.num_metrics())
    }

    fn observation_count(&self) -> Option<usize> {
        self.model.as_ref().map(|m| m.len())
    }

    fn x_row(&self, idx: usize) -> Result<Array1<f64>, ENNError> {
        let model = self
            .model
            .as_ref()
            .ok_or_else(|| ENNError::InvalidParameter("Surrogate not fitted".to_string()))?;
        model.rows().row_x(idx)
    }

    fn y_row(&self, idx: usize) -> Result<Array1<f64>, ENNError> {
        let model = self
            .model
            .as_ref()
            .ok_or_else(|| ENNError::InvalidParameter("Surrogate not fitted".to_string()))?;
        model.natural_y(idx)
    }

    fn x_slice(&self, idx: usize) -> Result<std::borrow::Cow<'_, [f64]>, ENNError> {
        let model = self
            .model
            .as_ref()
            .ok_or_else(|| ENNError::InvalidParameter("Surrogate not fitted".to_string()))?;
        if let Some(slice) = model.backend.slice_x(idx)? {
            return Ok(std::borrow::Cow::Borrowed(slice));
        }
        let row = model.rows().row_x(idx)?;
        Ok(std::borrow::Cow::Owned(row.into_raw_vec_and_offset().0))
    }

    fn y_slice(&self, idx: usize) -> Result<std::borrow::Cow<'_, [f64]>, ENNError> {
        let model = self
            .model
            .as_ref()
            .ok_or_else(|| ENNError::InvalidParameter("Surrogate not fitted".to_string()))?;
        if !model.bounded_outputs
            && model.stiefel.is_none()
            && model.affine.is_none()
            && let Some(slice) = model.backend.slice_y(idx)?
        {
            return Ok(std::borrow::Cow::Borrowed(slice));
        }
        let row = model.natural_y(idx)?;
        Ok(std::borrow::Cow::Owned(row.into_raw_vec_and_offset().0))
    }

    fn observations_y(&self) -> Result<Option<Array2<f64>>, ENNError> {
        let model = match self.model.as_ref() {
            Some(m) => m,
            None => return Ok(None),
        };
        let n = model.len();
        if n == 0 {
            return Ok(None);
        }
        let mut y = Array2::zeros((n, model.num_metrics()));
        for i in 0..n {
            y.row_mut(i).assign(&model.natural_y(i)?);
        }
        Ok(Some(y))
    }

    fn observations_x(&self) -> Result<Option<Array2<f64>>, ENNError> {
        let model = match self.model.as_ref() {
            Some(m) => m,
            None => return Ok(None),
        };
        let n = model.len();
        if n == 0 {
            return Ok(None);
        }
        let mut x = Array2::zeros((n, model.num_dim()));
        for i in 0..n {
            x.row_mut(i).assign(&model.rows().row_x(i)?);
        }
        Ok(Some(x))
    }

    fn schedule_flush(&self) -> Result<(), ENNError> {
        if let Some(model) = &self.model
            && model.backend.is_disk()
        {
            model.backend.clone().schedule_flush()?;
        }
        Ok(())
    }

    fn wait_flush(&self) -> Result<(), ENNError> {
        if let Some(model) = &self.model
            && model.backend.is_disk()
        {
            model.backend.clone().wait_flush()?;
        }
        Ok(())
    }

    fn release_pages(&self) -> Result<(), ENNError> {
        if let Some(model) = &self.model {
            model.index_access().release_pages()?;
        }
        Ok(())
    }

    fn predict(&self, x: &ArrayView2<f64>) -> Result<SurrogatePrediction, ENNError> {
        let model = self
            .model
            .as_ref()
            .ok_or_else(|| ENNError::InvalidParameter("Surrogate not fitted".to_string()))?;
        let params = match self.params.as_ref() {
            Some(p) => *p,
            None => self.seed_params()?,
        };

        let flags = PosteriorFlags::new()
            .tie_neighbors(false)
            .adaptive_neighbors(self.config.adapt_neighbors);
        let posterior = model.posterior(x, &params, &flags)?;

        let mu = posterior
            .mu
            .into_dimensionality::<ndarray::Ix2>()
            .map_err(|e| ENNError::InvalidParameter(format!("Shape error: {}", e)))?;
        let mut se = posterior
            .se
            .into_dimensionality::<ndarray::Ix2>()
            .map_err(|e| ENNError::InvalidParameter(format!("Shape error: {}", e)))?;
        if let Some(ys) = self.config.y_scale
            && (self.config.num_candidates == 0 || self.config.num_samples == 0)
        {
            let cur = model.output_scale();
            for m in 0..se.ncols() {
                let denom = cur[m].max(1.0e-12);
                let factor = ys / denom;
                for i in 0..se.nrows() {
                    se[[i, m]] *= factor;
                }
            }
        }

        Ok(SurrogatePrediction { mu, se })
    }

    fn sample(
        &self,
        x: &ArrayView2<f64>,
        num_samples: usize,
        rng: Prng,
    ) -> Result<(Array3<f64>, Prng), ENNError> {
        let model = self
            .model
            .as_ref()
            .ok_or_else(|| ENNError::InvalidParameter("Surrogate not fitted".to_string()))?;
        let seeded;
        let params = match self.params.as_ref() {
            Some(params) => params,
            None => {
                seeded = self.seed_params()?;
                &seeded
            }
        };

        let (rng, seed_bytes) = rng.next_bytes::<8>();
        let base_seed = u64::from_le_bytes(seed_bytes) as i64;
        let function_seeds: Vec<i64> = (0..num_samples as i64).map(|i| base_seed + i).collect();

        let flags = PosteriorFlags::default().adaptive_neighbors(self.config.adapt_neighbors);
        let (draws, _) = model.posterior_draw(x, params, &function_seeds, &flags)?;

        Ok((draws, rng))
    }

    fn lengthscales(&self) -> Option<Array1<f64>> {
        self.model.as_ref()?.trust_sides().map(Array1::from)
    }

    fn y_bounds(&self) -> Option<&Array2<f64>> {
        self.model
            .as_ref()
            .filter(|m| m.bounded_outputs())
            .map(ENN::y_bounds)
            .or(self.config.y_bounds.as_ref())
    }

    fn naturalize_y(&self, z: &ArrayView2<f64>) -> Array2<f64> {
        match self.y_bounds() {
            Some(bounds) => crate::y_bounds::inv_y(*z, bounds),
            None => z.to_owned(),
        }
    }

    fn warp_y(&self, y: &ArrayView2<f64>) -> Result<Array2<f64>, ENNError> {
        match self.y_bounds() {
            Some(bounds) => crate::y_bounds::warp_y(*y, bounds),
            None => Ok(y.to_owned()),
        }
    }

    fn freeze_surrogate(&self, buf: &mut Vec<u8>) -> Result<(), ENNError> {
        use crate::snapshot_io::{write_bool, write_int, write_real};
        match &self.model {
            Some(model) => {
                write_bool(buf, true);
                model.freeze_model(buf)?;
            }
            None => {
                write_bool(buf, false);
                return Ok(());
            }
        }
        match self.params {
            Some(p) => {
                write_bool(buf, true);
                write_int(buf, p.k_neighbors);
                write_real(buf, p.epistemic_scale);
                write_real(buf, p.aleatoric_scale);
            }
            None => write_bool(buf, false),
        }
        match &self.fitter {
            Some(fitter) => {
                write_bool(buf, true);
                fitter.freeze_fitter(buf);
            }
            None => write_bool(buf, false),
        }
        Ok(())
    }

    fn hash_surrogate(&self, buf: &mut Vec<u8>) {
        let _ = self.freeze_surrogate(buf);
    }

    fn clone_box(&self) -> Result<BoxedSurrogate, ENNError> {
        Ok(Box::new(self.clone()))
    }
}
