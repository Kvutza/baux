pub mod enn;
mod inspection;

pub use enn::DiskBpannEnnBackend;

pub(crate) fn persist_bounds(
    work_dir: &std::path::Path,
    bounds: &ndarray::Array2<f64>,
) -> Result<(), crate::error::ENNError> {
    let path = work_dir.join("metadata.json");
    if !path.exists() {
        return Ok(());
    }
    let text = std::fs::read_to_string(&path)
        .map_err(|e| crate::error::ENNError::InvalidParameter(e.to_string()))?;
    let updated = crate::y_bounds::patch_metadata(&text, bounds)?;
    std::fs::write(path, updated)
        .map_err(|e| crate::error::ENNError::InvalidParameter(e.to_string()))
}

pub(crate) fn load_bounds(
    work_dir: &std::path::Path,
    metrics: usize,
) -> Result<Option<ndarray::Array2<f64>>, crate::error::ENNError> {
    let path = work_dir.join("metadata.json");
    if !path.exists() {
        return Ok(None);
    }
    let text = std::fs::read_to_string(path)
        .map_err(|e| crate::error::ENNError::InvalidParameter(e.to_string()))?;
    crate::y_bounds::parse_metadata(&text, metrics)
}

pub(crate) type TrainRows = (
    ndarray::Array2<f64>,
    ndarray::Array2<f64>,
    Option<ndarray::Array2<f64>>,
);
