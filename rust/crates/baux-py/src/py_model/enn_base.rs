//! Read-only ENN state base class and argument parsers for Python bindings.

use crate::py_device::metric_dict;
use numpy::{IntoPyArray, PyArray2};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

type PyRows<'py> = (
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
    Option<Bound<'py, PyArray2<f64>>>,
);

pub(super) struct TailArgs<'py> {
    pub(super) storage: Option<String>,
    pub(super) metric: Option<Bound<'py, PyAny>>,
    pub(super) config_path: Option<String>,
}

/// Base class holding immutable ENN state and inspection methods.
#[pyclass(name = "EnnBase", subclass, frozen, from_py_object)]
#[derive(Clone)]
pub struct EnnBase {
    pub(crate) inner: baux::ENN,
    pub(crate) driver: baux::IndexDriver,
}

#[pymethods]
impl EnnBase {
    #[getter]
    fn device(&self) -> &'static str {
        match self.driver {
            baux::IndexDriver::Metal => "metal",
            baux::IndexDriver::Cuda | baux::IndexDriver::Cuvs | baux::IndexDriver::CuvsCagra => {
                "cuda"
            }
            baux::IndexDriver::OpenCl => "opencl",
            baux::IndexDriver::WebGpu => "webgpu",
            _ => "cpu",
        }
    }

    fn index_bytes(&self) -> PyResult<usize> {
        self.inner
            .index_access()
            .memory_bytes()
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    #[getter]
    fn y_bounds<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.inner.y_bounds().clone().into_pyarray(py)
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }

    #[getter]
    fn num_outputs(&self) -> usize {
        self.inner.num_outputs()
    }

    #[getter]
    fn num_dim(&self) -> usize {
        self.inner.num_dim()
    }

    #[getter]
    fn diagonal_metric<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        metric_dict(py, &self.inner)
    }

    fn train_rows<'py>(&self, py: Python<'py>, indices: Vec<usize>) -> PyResult<PyRows<'py>> {
        let (x, y, yvar) = self
            .inner
            .natural_rows(&indices)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok((
            x.into_pyarray(py),
            y.into_pyarray(py),
            yvar.map(|a| a.into_pyarray(py)),
        ))
    }

    fn x_obs<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let n = self.inner.len();
        if n == 0 {
            return Ok(ndarray::Array2::<f64>::zeros((0, self.inner.num_dim())).into_pyarray(py));
        }
        let indices: Vec<usize> = (0..n).collect();
        let (x, _, _) = self
            .inner
            .natural_rows(&indices)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(x.into_pyarray(py))
    }

    fn y_obs<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let n = self.inner.len();
        if n == 0 {
            return Ok(
                ndarray::Array2::<f64>::zeros((0, self.inner.num_outputs())).into_pyarray(py)
            );
        }
        let indices: Vec<usize> = (0..n).collect();
        let (_, y, _) = self
            .inner
            .natural_rows(&indices)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(y.into_pyarray(py))
    }

    fn yvar_obs<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyArray2<f64>>>> {
        let n = self.inner.len();
        if n == 0 {
            return Ok(None);
        }
        let indices: Vec<usize> = (0..n).collect();
        let (_, _, yvar) = self
            .inner
            .natural_rows(&indices)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(yvar.map(|a| a.into_pyarray(py)))
    }

    fn row_y<'py>(&self, py: Python<'py>, i: usize) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let row = self
            .inner
            .natural_y(i)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(row.insert_axis(ndarray::Axis(0)).into_pyarray(py))
    }
}

fn dup_err(name: &str) -> PyErr {
    PyTypeError::new_err(format!("ENN() got multiple values for argument '{name}'"))
}

pub(super) fn parse_tail<'py>(
    extra: &Bound<'py, PyTuple>,
    kwargs: Option<&Bound<'py, PyDict>>,
) -> PyResult<TailArgs<'py>> {
    let n = extra.len();
    if n > 3 {
        return Err(PyTypeError::new_err(format!(
            "ENN() takes at most 13 positional arguments ({} given)",
            10 + n
        )));
    }
    let mut storage: Option<String> = if n >= 1 {
        extra.get_item(0)?.extract()?
    } else {
        None
    };
    let mut metric: Option<Bound<'py, PyAny>> = if n >= 2 {
        let item = extra.get_item(1)?;
        (!item.is_none()).then_some(item)
    } else {
        None
    };
    let mut config_path: Option<String> = if n >= 3 {
        extra.get_item(2)?.extract()?
    } else {
        None
    };
    if let Some(dict) = kwargs {
        for (k, v) in dict.iter() {
            let key: String = k.extract()?;
            match key.as_str() {
                "storage" if n >= 1 => return Err(dup_err("storage")),
                "storage" => storage = v.extract()?,
                "metric" if n >= 2 => return Err(dup_err("metric")),
                "metric" => metric = (!v.is_none()).then_some(v),
                "config_path" if n >= 3 => return Err(dup_err("config_path")),
                "config_path" => config_path = v.extract()?,
                other => {
                    return Err(PyTypeError::new_err(format!(
                        "ENN() got an unexpected keyword argument '{other}'"
                    )));
                }
            }
        }
    }
    Ok(TailArgs {
        storage,
        metric,
        config_path,
    })
}

pub(super) fn parse_dist(
    metric: &str,
    local_k: Option<usize>,
) -> PyResult<baux::semantics::neighbor::DistanceMetric> {
    use baux::semantics::neighbor::DistanceMetric;
    let k = local_k.unwrap_or(8).max(1);
    match metric.to_ascii_lowercase().as_str() {
        "euclidean" | "l2" | "squared_l2" => Ok(DistanceMetric::Euclidean),
        "conformal" => Ok(DistanceMetric::Conformal { local_k: k }),
        "hyperbolic" | "poincare" | "halfspace" => Ok(DistanceMetric::Hyperbolic { local_k: k }),
        "wasserstein" | "ot" | "scale-transport" | "scale_transport" => {
            Ok(DistanceMetric::Wasserstein { local_k: k })
        }
        _ => Err(PyValueError::new_err(format!(
            "Unknown distance metric: {metric}"
        ))),
    }
}
