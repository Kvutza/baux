//! Compile-time typestate ENN surrogate preventing `predict` before `fit`.

use std::borrow::Cow;
use std::sync::Arc;

use ndarray::ArrayView2;

use crate::error::ENNError;
use crate::hash::AffineKey;
use crate::model::ENN;
use crate::params::ENNParams;
use crate::surrogate::{ENNSurrogate, ENNSurrogateConfig, SurrogatePrediction};
use crate::surrogate_api::{ObservationView, Predictor};

/// Typestate marker for an unfitted surrogate model.
#[derive(Clone, Copy, Debug, Default)]
pub struct Unfitted;

/// Typestate payload for a fitted ENN surrogate model with $O(1)$ `Arc`
/// sharing.
#[derive(Clone)]
pub struct Fitted {
    inner: Arc<ENNSurrogate>,
}

/// Compile-time typestate ENN surrogate preventing `predict` before `fit`.
#[diagnostic::on_type_error(
    note = "surrogate typestate mismatch: call `.fit(...)` on `TypedSurrogate<Unfitted>` before `.predict(...)`"
)]
#[derive(Clone)]
pub struct TypedSurrogate<State = Unfitted> {
    config: Arc<ENNSurrogateConfig>,
    state: State,
}

impl TypedSurrogate<Unfitted> {
    pub fn new(config: ENNSurrogateConfig) -> Self {
        Self {
            config: Arc::new(config),
            state: Unfitted,
        }
    }

    /// Pure functional surrogate fit consuming an [`AffineKey`] and returning
    /// `(fitted, next_key)`.
    pub fn fit_key(
        self,
        x: &ArrayView2<f64>,
        y: &ArrayView2<f64>,
        yvar: Option<&ArrayView2<f64>>,
        key: AffineKey,
    ) -> Result<(TypedSurrogate<Fitted>, AffineKey), ENNError> {
        let (draw_key, next_key) = key.step();
        let inner = ENNSurrogate::new((*self.config).clone());
        let (inner, _) = inner.fit(x, y, yvar, draw_key.prng())?;
        Ok((
            TypedSurrogate {
                config: self.config,
                state: Fitted {
                    inner: Arc::new(inner),
                },
            },
            next_key,
        ))
    }
}

impl TypedSurrogate<Fitted> {
    #[inline(always)]
    pub fn model(&self) -> &ENN {
        self.state
            .inner
            .model()
            .expect("TypedSurrogate<Fitted> typestate guarantees fitted model")
    }

    #[inline(always)]
    pub fn params(&self) -> &ENNParams {
        self.state
            .inner
            .params()
            .expect("TypedSurrogate<Fitted> typestate guarantees fitted params")
    }

    /// Posterior prediction on a guaranteed-fitted surrogate.
    pub fn predict(&self, x: &ArrayView2<f64>) -> Result<SurrogatePrediction, ENNError> {
        self.state.inner.predict(x)
    }

    /// Pure functional observation append consuming `self` and an [`AffineKey`]
    /// and returning `(updated, next_key)` with FBIP in-place mutation when
    /// uniquely owned.
    pub fn append_key(
        mut self,
        x_new: &ArrayView2<f64>,
        y_new: &ArrayView2<f64>,
        yvar_new: Option<&ArrayView2<f64>>,
        key: AffineKey,
    ) -> Result<(Self, AffineKey), ENNError> {
        let (draw_key, next_key) = key.step();
        let inner = Arc::try_unwrap(self.state.inner).unwrap_or_else(|arc| (*arc).clone());
        let (updated, _) = inner.fit_append(x_new, y_new, yvar_new, draw_key.prng())?;
        self.state.inner = Arc::new(updated);
        Ok((self, next_key))
    }
}

impl Predictor for TypedSurrogate<Fitted> {
    #[inline]
    fn predict_batch(&self, x: &ArrayView2<f64>) -> Result<SurrogatePrediction, ENNError> {
        self.predict(x)
    }
}

impl ObservationView for TypedSurrogate<Fitted> {
    type Row<'a> = Cow<'a, [f64]>;

    #[inline]
    fn obs_len(&self) -> usize {
        self.state.inner.observation_count().unwrap_or(0)
    }

    #[inline]
    fn view_x<'a>(&'a self, idx: usize) -> Result<Self::Row<'a>, ENNError> {
        self.state.inner.x_slice(idx)
    }

    #[inline]
    fn view_y<'a>(&'a self, idx: usize) -> Result<Self::Row<'a>, ENNError> {
        self.state.inner.y_slice(idx)
    }
}
