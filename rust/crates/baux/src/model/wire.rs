//! Binary freeze/thaw serialization for `ENN`.

use std::sync::Arc;

use ndarray::{Array1, Array2};

use crate::error::ENNError;
use crate::metric_auto::AutoMetric;
use crate::snapshot_io::{
    MAX_DIM, MAX_METRICS, MAX_OBS, WireReader, bad_state, write_arr, write_bool, write_len,
    write_mat,
};

use super::build::open_storage;
use super::codomain::PureScaleCache;
use super::{ENN, ModelOptions};

struct ThawedRows {
    x: Array2<f64>,
    y: Array2<f64>,
    yvar: Option<Array2<f64>>,
}

struct ThawedScales {
    scale_x: bool,
    metric_fixed: bool,
    x_scale: Array1<f64>,
    built_scale: Array1<f64>,
    y_scale: Array1<f64>,
    y_sum: Array1<f64>,
    y_sumsq: Array1<f64>,
    x_sum: Array1<f64>,
    x_sumsq: Array1<f64>,
}

fn read_rows(
    reader: &mut WireReader<'_>,
    n: usize,
    num_dim: usize,
    num_metrics: usize,
) -> Result<ThawedRows, ENNError> {
    let x = reader.read_mat(n, num_dim, true)?;
    let y = reader.read_mat(n, num_metrics, true)?;
    if x.shape() != [n, num_dim] || y.shape() != [n, num_metrics] {
        return Err(bad_state("frozen ENN matrix shape mismatch"));
    }
    let yvar = if reader.read_bool()? {
        let yv = reader.read_mat(n, num_metrics, true)?;
        if yv.shape() != [n, num_metrics] || yv.iter().any(|&v| v < 0.0) {
            return Err(bad_state("invalid frozen ENN yvar matrix"));
        }
        Some(yv)
    } else {
        None
    };
    Ok(ThawedRows { x, y, yvar })
}

fn read_scales(
    reader: &mut WireReader<'_>,
    num_dim: usize,
    num_metrics: usize,
) -> Result<ThawedScales, ENNError> {
    let scale_x = reader.read_bool()?;
    let metric_fixed = reader.read_bool()?;
    let x_scale = reader.read_arr(num_dim, true)?;
    let built_scale = reader.read_arr(num_dim, true)?;
    let y_scale = reader.read_arr(num_metrics, true)?;
    if x_scale.iter().chain(built_scale.iter()).any(|&v| v <= 0.0)
        || y_scale.iter().any(|&v| v <= 0.0)
    {
        return Err(bad_state("frozen ENN scales must be positive"));
    }
    Ok(ThawedScales {
        scale_x,
        metric_fixed,
        x_scale,
        built_scale,
        y_scale,
        y_sum: reader.read_arr(num_metrics, true)?,
        y_sumsq: reader.read_arr(num_metrics, true)?,
        x_sum: reader.read_arr(num_dim, true)?,
        x_sumsq: reader.read_arr(num_dim, true)?,
    })
}

fn read_metric(
    reader: &mut WireReader<'_>,
    num_dim: usize,
    num_metrics: usize,
    tied: &[Vec<usize>],
    mut unscaled: Vec<usize>,
) -> Result<(Option<AutoMetric>, Vec<usize>), ENNError> {
    if !reader.read_bool()? {
        return Ok((None, unscaled));
    }
    let only_extra: Vec<usize> = unscaled
        .iter()
        .copied()
        .filter(|j| !tied.iter().flatten().any(|t| t == j))
        .collect();
    let metric = AutoMetric::thaw_metric(num_dim, num_metrics, tied.to_vec(), only_extra, reader)?;
    for &j in tied.iter().flatten() {
        if !unscaled.contains(&j) {
            unscaled.push(j);
        }
    }
    unscaled.sort_unstable();
    unscaled.dedup();
    Ok((Some(metric), unscaled))
}

impl ENN {
    pub(crate) fn freeze_model(&self, buf: &mut Vec<u8>) -> Result<(), ENNError> {
        let _ = self.backend.clone().wait_flush()?;
        let n = self.num_obs;
        let indices: Vec<usize> = (0..n).collect();
        let (x, y_stored, yvar_stored) = if n > 0 {
            self.rows().train_rows(&indices)?
        } else {
            (
                Array2::zeros((0, self.num_dim)),
                Array2::zeros((0, self.num_metrics)),
                None,
            )
        };
        write_len(buf, n);
        write_len(buf, self.num_dim);
        write_len(buf, self.num_metrics);
        write_mat(buf, &x);
        write_mat(buf, &y_stored);
        match yvar_stored {
            Some(ref yv) => {
                write_bool(buf, true);
                write_mat(buf, yv);
            }
            None => write_bool(buf, false),
        }
        write_bool(buf, self.scale_x);
        write_bool(buf, self.metric_fixed);
        write_arr(buf, &self.x_scale);
        write_arr(buf, self.built_scale.as_deref().unwrap_or(&self.x_scale));
        write_arr(buf, &self.y_scale);
        write_arr(buf, &self.y_sum);
        write_arr(buf, &self.y_sumsq);
        write_arr(buf, &self.x_sum);
        write_arr(buf, &self.x_sumsq);
        match &self.metric {
            Some(m) => {
                write_bool(buf, true);
                m.freeze_metric(buf);
            }
            None => write_bool(buf, false),
        }
        let law_tag: u8 = match self.uncertainty_law {
            baux::semantics::neighbor::UncertaintyLaw::InversePrecision => 0,
            baux::semantics::neighbor::UncertaintyLaw::BiasVariance => 1,
            baux::semantics::neighbor::UncertaintyLaw::Geometric => 2,
        };
        crate::snapshot_io::write_byte(buf, law_tag);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn thaw_model(
        options: ModelOptions,
        tied: Vec<Vec<usize>>,
        unscaled: Vec<usize>,
        geometry: baux::semantics::neighbor::DistanceMetric,
        stiefel: Option<baux::semantics::stiefel::Stiefel>,
        affine: Option<baux::semantics::affine::Affine>,
        reader: &mut WireReader<'_>,
    ) -> Result<Self, ENNError> {
        let n = reader.read_len(MAX_OBS)?;
        let num_dim = reader.read_len(MAX_DIM)?;
        let num_metrics = reader.read_len(MAX_METRICS)?;
        if num_dim == 0 || num_metrics == 0 {
            return Err(bad_state("frozen ENN model must have positive shape"));
        }
        crate::metric_weights::validate_tied(&tied, num_dim)?;
        if unscaled.iter().any(|&d| d >= num_dim) {
            return Err(bad_state("frozen ENN unscaled dimension out of range"));
        }
        let rows = read_rows(reader, n, num_dim, num_metrics)?;
        let sc = read_scales(reader, num_dim, num_metrics)?;
        let (metric, model_unscaled) = read_metric(reader, num_dim, num_metrics, &tied, unscaled)?;
        let uncertainty_law = match reader.read_byte()? {
            0 => baux::semantics::neighbor::UncertaintyLaw::InversePrecision,
            1 => baux::semantics::neighbor::UncertaintyLaw::BiasVariance,
            2 => baux::semantics::neighbor::UncertaintyLaw::Geometric,
            _ => return Err(bad_state("invalid frozen uncertainty_law tag")),
        };
        let y_bounds = options
            .y_bounds
            .unwrap_or_else(|| crate::y_bounds::unbounded_bounds(num_metrics));
        crate::y_bounds::validate_bounds(&y_bounds, num_metrics)?;
        let bounded_outputs = !crate::y_bounds::identity_bounds(&y_bounds);
        let backend = open_storage(
            options.storage,
            options.driver,
            options.work_dir.clone(),
            rows.x,
            rows.y,
            rows.yvar,
            sc.scale_x,
            sc.x_scale.clone(),
        )
        .map_err(|e| bad_state(e.to_string()))?;
        let initial_scale_info = Arc::new((Arc::from([]), 0, 1.0, 1.0));
        let mut model = Self {
            metric,
            metric_fixed: sc.metric_fixed,
            built_scale: backend.is_disk().then(|| Arc::new(sc.built_scale)),
            unscaled_dims: Arc::new(model_unscaled),
            tied_groups: Arc::new(tied),
            backend,
            num_obs: n,
            num_dim,
            num_metrics,
            scale_x: sc.scale_x,
            x_scale: Arc::new(sc.x_scale),
            y_scale: Arc::new(sc.y_scale),
            y_bounds: Arc::new(y_bounds),
            bounded_outputs,
            stiefel: None,
            affine: None,
            y_sum: Arc::new(sc.y_sum),
            y_sumsq: Arc::new(sc.y_sumsq),
            x_sum: Arc::new(sc.x_sum),
            x_sumsq: Arc::new(sc.x_sumsq),
            work_dir: options.work_dir.map(Arc::new),
            dist_metric: geometry,
            uncertainty_law,
            scale_table: None,
            scale_info: initial_scale_info.clone(),
            scale_cache: PureScaleCache(initial_scale_info),
        };
        if let Some(st) = stiefel {
            model = model.with_stiefel(st)?;
        }
        if let Some(aff) = affine {
            model = model.with_affine(aff)?;
        }
        model.y_metadata()?;
        Ok(model.refresh_scales())
    }
}
