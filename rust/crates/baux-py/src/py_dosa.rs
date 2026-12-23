//! Certified lossless DoSA (`[MF26]`) exact Top-K indexer binding.

use bayesop::lower::pisa::{DosaCfg, DosaOut, dosa_ir};
use executor::target::Cpu;
use numpy::{IntoPyArray, PyArray2, PyReadonlyArray1, PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

fn flat_dyn(values: &PyReadonlyArrayDyn<f64>, name: &str) -> PyResult<Vec<f64>> {
    values
        .as_array()
        .as_slice()
        .map(<[f64]>::to_vec)
        .ok_or_else(|| PyValueError::new_err(format!("{name} must be contiguous")))
}

/// Exact certified DoSA Top-K over `(q, k, weights, starts, ends)`, lowered
/// to unified-IR kernels (`device="cpu"` or `"metal"`; scores are computed
/// in f32 by the IR plan).
///
/// Returns padded int64 indices (`-1` padding), padded float64 scores
/// (`NaN` padding), and a telemetry dict.
#[pyfunction(name = "dosa_topk")]
#[pyo3(signature = (q, k, w, starts, ends, top_k, budget=0, capacity=0, device="cpu"))]
#[allow(clippy::too_many_arguments)]
pub fn py_dosa<'py>(
    py: Python<'py>,
    q: PyReadonlyArrayDyn<f64>,
    k: PyReadonlyArrayDyn<f64>,
    w: PyReadonlyArrayDyn<f64>,
    starts: PyReadonlyArray1<i64>,
    ends: PyReadonlyArray1<i64>,
    top_k: usize,
    budget: usize,
    capacity: usize,
    device: &str,
) -> PyResult<(
    Bound<'py, PyArray2<i64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyDict>,
)> {
    let q_shape = q.shape().to_vec();
    let k_shape = k.shape().to_vec();
    let w_shape = w.shape().to_vec();
    if q_shape.len() != 3 || k_shape.len() != 2 || w_shape.len() != 2 {
        return Err(PyValueError::new_err(
            "DoSA expects q [rows, heads, dim], k [keys, dim], w [rows, heads]",
        ));
    }
    let (rows, heads, dim) = (q_shape[0], q_shape[1], q_shape[2]);
    if k_shape[1] != dim || w_shape != [rows, heads] {
        return Err(PyValueError::new_err("DoSA shape mismatch"));
    }
    let to_usize = |values: &[i64], name: &str| -> PyResult<Vec<usize>> {
        values
            .iter()
            .map(|&v| {
                usize::try_from(v).map_err(|_| {
                    PyValueError::new_err(format!("{name} values must be non-negative"))
                })
            })
            .collect()
    };
    let starts_v = to_usize(starts.as_slice().unwrap_or(&[]), "starts")?;
    let ends_v = to_usize(ends.as_slice().unwrap_or(&[]), "ends")?;
    let to_f32 = |v: Vec<f64>| v.iter().map(|&x| x as f32).collect::<Vec<f32>>();
    let (q32, k32, w32) = (
        to_f32(flat_dyn(&q, "q")?),
        to_f32(flat_dyn(&k, "k")?),
        to_f32(flat_dyn(&w, "w")?),
    );
    let starts_u32: Vec<u32> = starts_v.iter().map(|&v| v as u32).collect();
    let ends_u32: Vec<u32> = ends_v.iter().map(|&v| v as u32).collect();
    let run_ir = |out: Result<DosaOut, String>| out.map_err(PyValueError::new_err);
    let out = match device {
        "cpu" => run_ir(dosa_ir::<Cpu>(
            Cpu,
            &q32,
            &k32,
            &w32,
            &starts_u32,
            &ends_u32,
            top_k,
            heads,
            dim,
            DosaCfg { budget, capacity },
        ))?,
        "metal" => {
            #[cfg(all(target_os = "macos", feature = "metal"))]
            {
                use autotune::Metal;
                let metal =
                    Metal::shared().map_err(|e| PyValueError::new_err(format!("metal: {e}")))?;
                run_ir(dosa_ir::<Metal>(
                    metal,
                    &q32,
                    &k32,
                    &w32,
                    &starts_u32,
                    &ends_u32,
                    top_k,
                    heads,
                    dim,
                    DosaCfg { budget, capacity },
                ))?
            }
            #[cfg(not(all(target_os = "macos", feature = "metal")))]
            {
                return Err(PyValueError::new_err(
                    "DoSA device='metal' is unavailable on this build",
                ));
            }
        }
        other => {
            return Err(PyValueError::new_err(format!(
                "DoSA device must be 'cpu' or 'metal', got {other:?}"
            )));
        }
    };
    let mut idx = vec![-1i64; rows * top_k];
    let mut scr = vec![f64::NAN; rows * top_k];
    for r in 0..rows {
        for (c, &j) in out.indices[r].iter().enumerate() {
            idx[r * top_k + c] = i64::from(j);
            scr[r * top_k + c] = out.scores[r][c];
        }
    }
    let idx_arr = numpy::ndarray::Array2::from_shape_vec((rows, top_k), idx)
        .map_err(|e| PyValueError::new_err(e.to_string()))?
        .into_pyarray(py);
    let scr_arr = numpy::ndarray::Array2::from_shape_vec((rows, top_k), scr)
        .map_err(|e| PyValueError::new_err(e.to_string()))?
        .into_pyarray(py);
    let stats = PyDict::new(py);
    stats.set_item("scored_full", out.stats.scored_full)?;
    stats.set_item("pruned", out.stats.pruned)?;
    stats.set_item("fallback_rows", out.stats.fallback_rows)?;
    stats.set_item("skip_rate", out.stats.skip_rate)?;
    Ok((idx_arr, scr_arr, stats))
}
