//! Checked byte geometry used at the host/device binding boundary.

/// Exact byte count, or rejection before either multiplication can overflow.
pub fn view_bytes(rows: u64, cols: u64, width: u64) -> Option<u64> {
    match rows.checked_mul(cols) {
        Some(elements) => elements.checked_mul(width),
        None => None,
    }
}

/// End of an in-bounds half-open span, including empty spans at the allocation
/// end.
pub fn span_end(capacity: u64, offset: u64, bytes: u64) -> Option<u64> {
    if offset > capacity {
        return None;
    }
    let remaining = capacity - offset;
    if bytes > remaining {
        None
    } else {
        Some(offset + bytes)
    }
}

/// Intersection of two nonempty half-open spans in the same allocation.
pub fn overlaps(a: u64, b: u64, c: u64, d: u64) -> bool {
    a < b && c < d && a < d && c < b
}

// The former finite `bounds`/`intersections` tests are instances of the
// forall characterizations of the extracted functions in Lean
// `Semantics.Buffer` (`bytesMatch`, `spanMatch`, `intersection`), so
// they are not duplicated here.
