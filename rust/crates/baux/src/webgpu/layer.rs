//! Pure `DenseLinear` construction, accessors, and dispatch wrapper.

use super::dense::{check_len, checked_mul2, checked_pos};
use super::{DenseLinear, dense_apply, resolve_device};
use crate::Device;

impl DenseLinear {
    /// Creates a linear layer `Y = X @ weight^T + bias`.
    /// `weight` has row-major shape `(out_features, in_features)`.
    pub fn new(
        out_features: usize,
        in_features: usize,
        weight: Vec<f32>,
        bias: Option<Vec<f32>>,
        device: Device,
    ) -> Result<Self, String> {
        checked_pos("out_features", out_features)?;
        checked_pos("in_features", in_features)?;
        let expected_w = checked_mul2(out_features, in_features, "DenseLinear.weight")?;
        check_len(&weight, expected_w, "weight")?;
        if let Some(ref b) = bias {
            check_len(b, out_features, "bias")?;
        }
        resolve_device(device)?;
        Ok(Self {
            out_features,
            in_features,
            weight,
            bias,
            device,
        })
    }

    pub const fn out_features(&self) -> usize {
        self.out_features
    }

    pub const fn in_features(&self) -> usize {
        self.in_features
    }

    pub const fn device(&self) -> Device {
        self.device
    }

    pub fn weight(&self) -> &[f32] {
        &self.weight
    }

    pub fn bias(&self) -> Option<&[f32]> {
        self.bias.as_deref()
    }

    /// Applies the linear projection to a row-major `[m, in_features]` input
    /// matrix.
    pub fn apply(&self, m: usize, x: &[f32]) -> Result<Vec<f32>, String> {
        dense_apply(
            m,
            self.out_features,
            self.in_features,
            x,
            &self.weight,
            self.bias.as_deref(),
            self.device,
        )
    }
}
