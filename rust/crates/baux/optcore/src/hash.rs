//! Hash-based deterministic random number generation.
//!
//! This module provides deterministic RNG functions using SplitMix64
//! and Box-Muller transform for generating standard normal variates.

use ndarray::{Array, ArrayD, IxDyn};
#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;
use thiserror::Error;

#[cfg(not(target_arch = "wasm32"))]
use crate::baux::neighbor_index::parallel::use_rayon;

/// Errors that can occur during hash-based RNG.
#[derive(Error, Debug, Clone, PartialEq)]
pub enum HashError {
    /// Invalid number of metrics.
    #[error("num_metrics must be positive, got {0}")]
    InvalidNumMetrics(i64),
    /// Dimension mismatch in inputs.
    #[error("Dimension mismatch: {0}")]
    DimensionMismatch(String),
}

pub use crate::baux::semantics::key::{AffineKey, Key};
pub use crate::baux::semantics::random::{
    Prng, auto_seed, box_muller, domain_prng, domain_seed, normal_metric, prng, resolve_seed,
    splitmix_f32, splitmix64, stream_prng, stream_seed, tune_seed, u64_f53,
};

/// Build sorted-unique neighbor indices and an inverse map for `data_indices`.
pub fn unique_inverse(data_indices: &[i64]) -> (Vec<i64>, Vec<usize>) {
    let unique_indices: Vec<i64> = {
        let mut v = data_indices.to_vec();
        v.sort_unstable();
        v.dedup();
        v
    };
    let inverse: Vec<usize> = data_indices
        .iter()
        .map(|&idx| {
            unique_indices
                .binary_search(&idx)
                .expect("all data_indices must exist in unique_indices")
        })
        .collect();
    (unique_indices, inverse)
}

/// Fast hash-based RNG for multiple seeds, indices, and metrics.
///
/// This is the optimized SplitMix64 + Box-Muller version that matches
/// the Python `normal_hash` function.
///
/// Seeds are processed in parallel; each seed's outputs are bit-identical to
/// the serial implementation (deterministic per `(seed, index, metric)`).
///
/// # Arguments
///
/// * `function_seeds` - Array of int64 seed values
/// * `data_indices` - Array of int indices (arbitrary shape)
/// * `num_metrics` - Number of metrics to generate per (seed, index) pair
///
/// # Returns
///
/// Array of shape (num_seeds, *data_indices.shape, num_metrics) containing
/// standard normal variates.
///
/// # Errors
///
/// Returns `HashError::InvalidNumMetrics` if num_metrics <= 0.
fn fill_hash(
    seed: i64,
    unique_indices: &[i64],
    inverse: &[usize],
    num_metrics: usize,
    unique_cache: &mut [f64],
    seed_out: &mut [f64],
) {
    let seed_u64 = seed as u64;
    for (ui, &unique_idx) in unique_indices.iter().enumerate() {
        for metric in 0..num_metrics {
            unique_cache[ui * num_metrics + metric] = normal_metric(seed_u64, unique_idx, metric);
        }
    }
    for (di, &inv) in inverse.iter().enumerate() {
        let src = inv * num_metrics;
        let dst = di * num_metrics;
        seed_out[dst..dst + num_metrics].copy_from_slice(&unique_cache[src..src + num_metrics]);
    }
}

pub fn normal_hash(
    function_seeds: &[i64],
    data_indices: &[i64],
    num_metrics: i64,
) -> Result<ArrayD<f64>, HashError> {
    if num_metrics <= 0 {
        return Err(HashError::InvalidNumMetrics(num_metrics));
    }

    let num_seeds = function_seeds.len();
    let num_indices = data_indices.len();
    let num_metrics = num_metrics as usize;
    let row_len = num_indices
        .checked_mul(num_metrics)
        .ok_or_else(|| HashError::DimensionMismatch("row_len overflow".into()))?;
    let total_len = num_seeds
        .checked_mul(row_len)
        .ok_or_else(|| HashError::DimensionMismatch("output size overflow".into()))?;
    if total_len == 0 {
        return Ok(Array::zeros(IxDyn(&[num_seeds, num_indices, num_metrics])));
    }

    let (unique_indices, inverse) = unique_inverse(data_indices);

    let mut flat = vec![0.0f64; total_len];

    #[cfg(not(target_arch = "wasm32"))]
    let ran_parallel = if use_rayon() {
        // Flat buffer (num_seeds, num_indices, num_metrics) in C order; fill by
        // seed in parallel.
        flat.par_chunks_mut(row_len)
            .zip(function_seeds.par_iter())
            .for_each_init(
                || vec![0.0f64; unique_indices.len() * num_metrics],
                |unique_cache, (seed_out, &seed)| {
                    fill_hash(
                        seed,
                        &unique_indices,
                        &inverse,
                        num_metrics,
                        unique_cache,
                        seed_out,
                    );
                },
            );
        true
    } else {
        false
    };
    #[cfg(target_arch = "wasm32")]
    let ran_parallel = false;

    if !ran_parallel {
        let mut row_cache = vec![0.0f64; unique_indices.len() * num_metrics];
        for (seed_offset, &seed) in function_seeds.iter().enumerate() {
            let seed_out = &mut flat[seed_offset * row_len..(seed_offset + 1) * row_len];
            fill_hash(
                seed,
                &unique_indices,
                &inverse,
                num_metrics,
                &mut row_cache,
                seed_out,
            );
        }
    }

    let output = Array::from_shape_vec(IxDyn(&[num_seeds, num_indices, num_metrics]), flat)
        .expect("flat buffer size matches output shape");
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_001() {
        // Known test value from SplitMix64 reference
        let x = 0x123456789ABCDEF0u64;
        let result = splitmix64(x);
        // Just verify it doesn't panic and produces deterministic output
        let result2 = splitmix64(x);
        assert_eq!(result, result2);
    }

    #[test]
    fn test_u64tof53range() {
        // u64_f53 should produce values in [0, 1)
        for x in [0u64, u64::MAX, 0x123456789ABCDEF0] {
            let f = u64_f53(x);
            assert!(
                (0.0..1.0).contains(&f),
                "u64_f53({}) = {} out of range",
                x,
                f
            );
        }
    }

    #[test]
    fn test_boxmullerfinite() {
        // Box-Muller should produce finite values for valid inputs
        let n = box_muller(0.5, 0.5);
        assert!(n.is_finite());
    }

    #[test]
    fn test_hashdeterminism() {
        let seeds = vec![42i64];
        let indices = vec![0i64, 1i64];

        let result1 = normal_hash(&seeds, &indices, 2).unwrap();
        let result2 = normal_hash(&seeds, &indices, 2).unwrap();

        assert_eq!(result1, result2);
    }

    #[test]
    fn test_hashseedsensitivity() {
        let seeds1 = vec![42i64];
        let seeds2 = vec![99i64];
        let indices = vec![0i64, 1i64];

        let result1 = normal_hash(&seeds1, &indices, 2).unwrap();
        let result2 = normal_hash(&seeds2, &indices, 2).unwrap();

        assert_ne!(result1, result2);
    }

    #[test]
    fn test_invalidnummetrics() {
        let seeds = vec![42i64];
        let indices = vec![0i64];

        assert!(matches!(
            normal_hash(&seeds, &indices, 0),
            Err(HashError::InvalidNumMetrics(0))
        ));

        assert!(matches!(
            normal_hash(&seeds, &indices, -1),
            Err(HashError::InvalidNumMetrics(-1))
        ));
    }

    #[test]
    fn test_outputshape() {
        let seeds = vec![1i64, 2i64]; // 2 seeds
        let indices = vec![0i64, 1i64, 2i64]; // 3 indices
        let num_metrics = 4;

        let result = normal_hash(&seeds, &indices, num_metrics).unwrap();

        assert_eq!(result.shape(), &[2, 3, 4]);
    }

    fn normal_serial(
        function_seeds: &[i64],
        data_indices: &[i64],
        num_metrics: i64,
    ) -> Result<ArrayD<f64>, HashError> {
        // Serial reference matching the pre-rayon algorithm (for parity
        // checks).
        if num_metrics <= 0 {
            return Err(HashError::InvalidNumMetrics(num_metrics));
        }
        let num_seeds = function_seeds.len();
        let num_indices = data_indices.len();
        let num_metrics = num_metrics as usize;
        let unique_indices: Vec<i64> = {
            let mut v = data_indices.to_vec();
            v.sort_unstable();
            v.dedup();
            v
        };
        let inverse: Vec<usize> = data_indices
            .iter()
            .map(|&idx| unique_indices.binary_search(&idx).expect("index present"))
            .collect();
        let mut output = Array::zeros(IxDyn(&[num_seeds, num_indices, num_metrics]));
        for (si, &seed) in function_seeds.iter().enumerate() {
            let seed_u64 = seed as u64;
            let mut unique_cache: Vec<Vec<f64>> = Vec::with_capacity(unique_indices.len());
            for &unique_idx in &unique_indices {
                let mut metric_values = Vec::with_capacity(num_metrics);
                for metric in 0..num_metrics {
                    metric_values.push(normal_metric(seed_u64, unique_idx, metric));
                }
                unique_cache.push(metric_values);
            }
            for (di, &inv) in inverse.iter().enumerate() {
                for metric in 0..num_metrics {
                    output[[si, di, metric]] = unique_cache[inv][metric];
                }
            }
        }
        Ok(output)
    }

    #[test]
    fn test_009() {
        let seeds: Vec<i64> = (0..64).collect();
        let indices = vec![0i64, 5, 5, 2, 9, 2];
        let parallel = normal_hash(&seeds, &indices, 2).unwrap();
        let serial = normal_serial(&seeds, &indices, 2).unwrap();
        assert_eq!(parallel, serial);
    }
}

/// Stable leaf key for a named tensor shared with external model runtimes.
pub use crate::baux::semantics::tensor::key as tensor_key;
