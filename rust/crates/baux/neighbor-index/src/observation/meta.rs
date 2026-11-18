use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use baux::neighbor_index::error::BpannError;

pub const FORMAT_VERSION: u32 = 1;
pub const MAX_DIM: usize = 2_097_152;
pub const MAX_STRIDE: usize = 32 * 1024 * 1024;
pub const INDEX_BACKEND: &str = "bpann_disk";

const STORE_FILES: &[&str] = &[
    "train_x.bin",
    "train_y.bin",
    "train_yvar.bin",
    "num_obs.bin",
    "indexed_rows.bin",
    "metadata.json",
    "metric.bin",
    "metric.pending",
    "metric.tmp",
];
const STORE_DIRS: &[&str] = &["index"];

/// Delete the persisted BPANN store while preserving unrelated files.
/// No backend may be open on `work_dir` when this is called.
pub fn remove_store(work_dir: &Path) -> Result<(), BpannError> {
    let gone = |result: std::io::Result<()>| match result {
        Err(error) if error.kind() != std::io::ErrorKind::NotFound => {
            Err(BpannError::InvalidParameter(error.to_string()))
        }
        _ => Ok(()),
    };
    for name in STORE_FILES {
        gone(fs::remove_file(work_dir.join(name)))?;
    }
    for name in STORE_DIRS {
        gone(fs::remove_dir_all(work_dir.join(name)))?;
    }
    Ok(())
}

pub fn check_dims(num_dim: usize) -> Result<(), BpannError> {
    let record_stride = num_dim * std::mem::size_of::<f64>();
    if num_dim > MAX_DIM {
        return Err(BpannError::InvalidParameter(format!(
            "num_dim {num_dim} exceeds maximum {MAX_DIM}"
        )));
    }
    if record_stride > MAX_STRIDE {
        return Err(BpannError::InvalidParameter(format!(
            "record_stride {record_stride} exceeds maximum {MAX_STRIDE}"
        )));
    }
    Ok(())
}

pub fn check_rows(new_n: usize) -> Result<(), BpannError> {
    if new_n >= u32::MAX as usize {
        return Err(BpannError::InvalidParameter(
            "row count exceeds u32::MAX".to_string(),
        ));
    }
    Ok(())
}

pub fn check_backend(work_dir: &Path, expected: &str) -> Result<(), BpannError> {
    if let Some(backend) = load_backend(work_dir)
        && backend != expected
    {
        return Err(BpannError::InvalidParameter(format!(
            "work_dir index_backend is {backend}, expected {expected}"
        )));
    }
    Ok(())
}

pub fn bpann_obs(work_dir: &Path) -> Option<usize> {
    let sidecar = work_dir.join("num_obs.bin");
    let from_sidecar = if let Ok(data) = fs::read(&sidecar) {
        if data.len() == 8 {
            Some(u64::from_le_bytes(data.try_into().ok()?) as usize)
        } else {
            None
        }
    } else {
        None
    };
    let from_meta = fs::read_to_string(work_dir.join("metadata.json"))
        .ok()
        .and_then(|text| parse_number(&text, "num_obs"));
    match (from_sidecar, from_meta) {
        (Some(sidecar), Some(meta)) => Some(sidecar.max(meta)),
        (Some(sidecar), None) => Some(sidecar),
        (None, Some(meta)) => Some(meta),
        (None, None) => None,
    }
}

pub fn write_obs(work_dir: &Path, num_obs: usize) -> Result<(), BpannError> {
    fs::write(work_dir.join("num_obs.bin"), (num_obs as u64).to_le_bytes())
        .map_err(|e| BpannError::InvalidParameter(e.to_string()))
}

#[derive(Clone, Debug)]
pub struct NumObsCounter {
    path: PathBuf,
    count: Arc<AtomicUsize>,
}

impl NumObsCounter {
    pub fn open(work_dir: &Path) -> Result<Self, BpannError> {
        let path = work_dir.join("num_obs.bin");
        let initial = if path.exists() {
            if let Ok(data) = fs::read(&path) {
                if data.len() == 8 {
                    u64::from_le_bytes(data.try_into().unwrap_or([0; 8])) as usize
                } else {
                    0
                }
            } else {
                0
            }
        } else {
            fs::write(&path, 0u64.to_le_bytes())
                .map_err(|e| BpannError::InvalidParameter(e.to_string()))?;
            0
        };
        Ok(Self {
            path,
            count: Arc::new(AtomicUsize::new(initial)),
        })
    }

    pub fn set(&self, num_obs: usize) {
        self.count.store(num_obs, Ordering::Relaxed);
        let _ = fs::write(&self.path, (num_obs as u64).to_le_bytes());
    }

    pub fn get(&self) -> usize {
        self.count.load(Ordering::Relaxed)
    }

    pub fn with_count(self, num_obs: usize) -> Self {
        self.set(num_obs);
        self
    }
}

pub fn write_rows(work_dir: &Path, indexed_rows: usize) -> Result<(), BpannError> {
    fs::write(
        work_dir.join("indexed_rows.bin"),
        (indexed_rows as u64).to_le_bytes(),
    )
    .map_err(|e| BpannError::InvalidParameter(e.to_string()))
}

pub fn load_rows(work_dir: &Path) -> Option<usize> {
    let sidecar = work_dir.join("indexed_rows.bin");
    if let Ok(data) = fs::read(&sidecar)
        && data.len() == 8
    {
        return Some(u64::from_le_bytes(data.try_into().ok()?) as usize);
    }
    let text = fs::read_to_string(work_dir.join("metadata.json")).ok()?;
    parse_number(&text, "indexed_rows")
}

pub fn load_backend(work_dir: &Path) -> Option<String> {
    let text = fs::read_to_string(work_dir.join("metadata.json")).ok()?;
    parse_string(&text, "index_backend")
}

pub fn write_metadata(
    work_dir: &Path,
    num_obs: usize,
    num_dim: usize,
    num_metrics: usize,
    scale_x: bool,
    indexed_rows: usize,
) -> Result<(), BpannError> {
    #[derive(deser::Serialize)]
    struct Metadata {
        format_version: u32,
        num_obs: usize,
        num_dim: usize,
        num_metrics: usize,
        scale_x: bool,
        index_backend: &'static str,
        indexed_rows: usize,
    }

    let json = baux::artifact::json::to_vec(&Metadata {
        format_version: FORMAT_VERSION,
        num_obs,
        num_dim,
        num_metrics,
        scale_x,
        index_backend: INDEX_BACKEND,
        indexed_rows,
    })
    .map_err(|e| BpannError::InvalidParameter(e.to_string()))?;
    fs::write(work_dir.join("metadata.json"), json)
        .map_err(|e| BpannError::InvalidParameter(e.to_string()))
}

fn value_of(text: &str, field: &str) -> Option<baux::artifact::json::Value> {
    let value: baux::artifact::json::Value = baux::artifact::json::from_str(text).ok()?;
    value.get(field).cloned()
}

pub(crate) fn parse_number(text: &str, field: &str) -> Option<usize> {
    let value = value_of(text, field)?;
    value
        .as_u64()
        .map(|v| v as usize)
        .or_else(|| value.as_i64().and_then(|v| usize::try_from(v).ok()))
}

pub fn parse_string(text: &str, field: &str) -> Option<String> {
    value_of(text, field)?.as_str().map(|s| s.to_string())
}
