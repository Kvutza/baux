//! Local-scale distance tables, geometry, and codomain transforms for `ENN`.

use std::sync::Arc;

use ndarray::{Array1, Array2};

use crate::backend::EnnBackend;
use crate::error::ENNError;

use super::ENN;

#[derive(Clone, Debug)]
pub(crate) struct PureScaleCache(pub(crate) Arc<crate::distance::ScaleInfo>);

impl Default for PureScaleCache {
    fn default() -> Self {
        Self(Arc::new((Arc::from([]), 0, 1.0, 1.0)))
    }
}

impl PureScaleCache {
    pub(crate) fn get(&self) -> Option<crate::distance::ScaleInfo> {
        if self.0.0.is_empty() {
            None
        } else {
            Some((*self.0).clone())
        }
    }

    pub(crate) fn set(
        &self,
        _info: crate::distance::ScaleInfo,
    ) -> Result<(), crate::distance::ScaleInfo> {
        Ok(())
    }
}

pub(crate) fn scale_info(
    table: &baux::semantics::neighbor::ScaleTable,
) -> Arc<crate::distance::ScaleInfo> {
    let sc: Arc<[f64]> = table.sqrt_scales().into();
    let s_min = sc.iter().copied().fold(f64::INFINITY, f64::min).max(1.0e-6);
    let s_max = sc.iter().copied().fold(1.0e-6_f64, f64::max).max(s_min);
    Arc::new((sc, table.k, s_min, s_max))
}

pub(crate) fn build_table(
    num_obs: usize,
    dist_metric: baux::semantics::neighbor::DistanceMetric,
    backend: &EnnBackend,
    scale_x: bool,
    x_scale: &Array1<f64>,
) -> Result<
    (
        Option<Arc<baux::semantics::neighbor::ScaleTable>>,
        Arc<crate::distance::ScaleInfo>,
    ),
    ENNError,
> {
    use crate::distance::distance_matrix;
    use baux::semantics::neighbor::{DistanceMetric, ScaleTable};

    let local_k = match dist_metric {
        DistanceMetric::Euclidean => return Ok((None, Arc::new((Arc::from([]), 0, 1.0, 1.0)))),
        DistanceMetric::Conformal { local_k }
        | DistanceMetric::Hyperbolic { local_k }
        | DistanceMetric::Wasserstein { local_k } => local_k.max(1),
    };
    if num_obs == 0 {
        let tbl = ScaleTable::empty(local_k);
        return Ok((
            Some(Arc::new(tbl)),
            Arc::new((Arc::from([]), local_k, 1.0, 1.0)),
        ));
    }
    let d2 = if let Some(tx) = backend.x_view() {
        distance_matrix(&tx, &tx, scale_x, &x_scale.view())
    } else {
        let ids: Vec<usize> = (0..num_obs).collect();
        let (tx, _, _) = backend.train_rows(&ids)?;
        distance_matrix(&tx.view(), &tx.view(), scale_x, &x_scale.view())
    };
    let table = ScaleTable::build(num_obs, local_k, |r, c| d2[[r, c]]);
    let info = scale_info(&table);
    Ok((Some(Arc::new(table)), info))
}

pub(crate) fn extend_table(
    prev: &baux::semantics::neighbor::ScaleTable,
    added: usize,
    backend: &EnnBackend,
    scale_x: bool,
    x_scale: &Array1<f64>,
) -> Result<
    (
        Arc<baux::semantics::neighbor::ScaleTable>,
        Arc<crate::distance::ScaleInfo>,
    ),
    ENNError,
> {
    use crate::distance::squared_l2;

    if added == 0 {
        return Ok((Arc::new(prev.clone()), scale_info(prev)));
    }
    let scale_view = x_scale.view();
    let table = if let Some(tx) = backend.x_view() {
        prev.extend(added, |r, c| {
            squared_l2(tx.row(r), tx.row(c), scale_x, scale_view)
        })
    } else {
        let total = prev.rows + added;
        let ids: Vec<usize> = (0..total).collect();
        let (tx, _, _) = backend.train_rows(&ids)?;
        prev.extend(added, |r, c| {
            squared_l2(tx.row(r), tx.row(c), scale_x, scale_view)
        })
    };
    let info = scale_info(&table);
    Ok((Arc::new(table), info))
}

impl ENN {
    /// Return a new `ENN` model configured with a local-scale pairwise
    /// [`baux::semantics::neighbor::Dissimilarity`] geometry.
    pub fn with_geometry(mut self, geometry: baux::semantics::neighbor::DistanceMetric) -> Self {
        self.dist_metric = geometry;
        self = self.refresh_scales();
        self
    }

    /// Return a new `ENN` model using the specified [`UncertaintyLaw`]
    /// (`InversePrecision`, `BiasVariance`, or `Geometric`).
    pub fn with_law(mut self, law: baux::semantics::neighbor::UncertaintyLaw) -> Self {
        self.uncertainty_law = law;
        self
    }

    pub fn uncertainty_law(&self) -> baux::semantics::neighbor::UncertaintyLaw {
        self.uncertainty_law
    }

    pub(crate) fn refresh_scales(mut self) -> Self {
        if matches!(
            self.dist_metric,
            baux::semantics::neighbor::DistanceMetric::Euclidean
        ) && self.scale_table.is_none()
            && self.scale_info.0.is_empty()
        {
            return self;
        }
        if let Ok((table, info)) = build_table(
            self.num_obs,
            self.dist_metric,
            &self.backend,
            self.scale_x,
            &self.x_scale,
        ) {
            self.scale_table = table;
            self.scale_info = info.clone();
            self.scale_cache = PureScaleCache(info);
        }
        self
    }

    pub(crate) fn update_scales(mut self, old_obs: usize, old_scale: &Array1<f64>) -> Self {
        use baux::semantics::neighbor::DistanceMetric;
        let local_k = match self.dist_metric {
            DistanceMetric::Euclidean => return self,
            DistanceMetric::Conformal { local_k }
            | DistanceMetric::Hyperbolic { local_k }
            | DistanceMetric::Wasserstein { local_k } => local_k.max(1),
        };
        let scale_same = !self.scale_x || self.x_scale.as_ref() == old_scale;
        let added = self.num_obs.saturating_sub(old_obs);
        if scale_same
            && let Some(prev) = self.scale_table.as_deref()
            && prev.rows == old_obs
            && prev.k == local_k
            && let Ok((table, info)) =
                extend_table(prev, added, &self.backend, self.scale_x, &self.x_scale)
        {
            self.scale_table = Some(table);
            self.scale_info = info.clone();
            self.scale_cache = PureScaleCache(info);
            return self;
        }
        self.refresh_scales()
    }

    pub fn scale_info(&self) -> &Arc<crate::distance::ScaleInfo> {
        &self.scale_info
    }

    /// Return the configured pairwise
    /// [`baux::semantics::neighbor::Dissimilarity`] geometry.
    pub fn geometry(&self) -> baux::semantics::neighbor::DistanceMetric {
        self.dist_metric
    }

    pub fn with_stiefel(mut self, st: baux::semantics::stiefel::Stiefel) -> Result<Self, ENNError> {
        if st.rows() != self.num_metrics {
            return Err(ENNError::InvalidParameter(format!(
                "Stiefel rows {} != num_metrics {}",
                st.rows(),
                self.num_metrics
            )));
        }
        self.stiefel = Some(Arc::new(st.with_count(self.num_obs)));
        Ok(self)
    }

    pub fn with_affine(mut self, aff: baux::semantics::affine::Affine) -> Result<Self, ENNError> {
        if aff.a.len() != self.num_metrics
            || aff.b.len() != self.num_metrics
            || aff.c.len() != self.num_metrics
        {
            return Err(ENNError::InvalidParameter(format!(
                "Affine cols {} != num_metrics {}",
                aff.a.len(),
                self.num_metrics
            )));
        }
        self.affine = Some(Arc::new(aff));
        Ok(self)
    }

    pub fn stiefel(&self) -> Option<&baux::semantics::stiefel::Stiefel> {
        self.stiefel.as_deref()
    }

    pub fn affine(&self) -> Option<&baux::semantics::affine::Affine> {
        self.affine.as_deref()
    }

    pub(crate) fn apply_codomain(
        &self,
        mu: &mut Array2<f64>,
        se: &mut Array2<f64>,
        se_epi: &mut Array2<f64>,
        se_ale: &mut Array2<f64>,
    ) -> Result<(), ENNError> {
        let nrows = mu.nrows();
        if nrows == 0 {
            return Ok(());
        }
        let dim = mu.raw_dim();
        if let Some(st) = self.stiefel.as_ref() {
            let f_mu = mu.as_standard_layout();
            let f_se = se.as_standard_layout();
            let s_old = f_se.as_slice().expect("standard layout");
            let (m_out, s_out) = st
                .transform_stein(f_mu.as_slice().expect("standard layout"), s_old, nrows)
                .map_err(ENNError::InvalidParameter)?;
            for (k, (&so, &sn)) in s_old.iter().zip(&s_out).enumerate() {
                let r = if so > 1.0e-12 { sn / so } else { 1.0 };
                se_epi.as_slice_memory_order_mut().expect("contiguous")[k] *= r;
                se_ale.as_slice_memory_order_mut().expect("contiguous")[k] *= r;
            }
            *mu = Array2::from_shape_vec(dim, m_out).unwrap();
            *se = Array2::from_shape_vec(dim, s_out).unwrap();
        }
        if let Some(aff) = self.affine.as_ref() {
            let flat_mu = mu.as_standard_layout();
            let cal_mu = aff
                .apply_mu(flat_mu.as_slice().expect("standard layout"), nrows)
                .map_err(ENNError::InvalidParameter)?;
            *mu = Array2::from_shape_vec(dim, cal_mu)
                .map_err(|e| ENNError::InvalidParameter(e.to_string()))?;
            for arr in [se, se_epi, se_ale] {
                let flat = arr.as_standard_layout();
                let scaled = aff
                    .apply_se(flat.as_slice().expect("standard layout"), nrows)
                    .map_err(ENNError::InvalidParameter)?;
                *arr = Array2::from_shape_vec(dim, scaled)
                    .map_err(|e| ENNError::InvalidParameter(e.to_string()))?;
            }
        }
        Ok(())
    }
}
