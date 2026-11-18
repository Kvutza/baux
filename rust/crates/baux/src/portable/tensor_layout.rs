//! Pure tensor dtype and byte-length layout calculations for compiled device
//! programs.

pub use crate::semantics::compute::Tensor;

pub type Result<T> = std::result::Result<T, String>;

pub(super) const DTYPES: [(&str, usize); 9] = [
    ("bool", 1),
    ("int32", 4),
    ("int64", 8),
    ("uint32", 4),
    ("uint64", 8),
    ("float16", 2),
    ("bfloat16", 2),
    ("float32", 4),
    ("float64", 8),
];

pub(super) fn layout(spec: &Tensor) -> Result<(u32, usize)> {
    Tensor::new(spec.shape.clone(), &spec.dtype)?;
    let (kind, (_, width)) = DTYPES
        .iter()
        .enumerate()
        .find(|(_, (name, _))| *name == spec.dtype)
        .ok_or("unsupported dtype")?;
    let bytes = spec
        .shape
        .iter()
        .try_fold(*width, |size, n| size.checked_mul(*n))
        .ok_or("tensor byte length overflows")?;
    Ok((kind as u32, bytes))
}
