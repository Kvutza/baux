//! Binary checkpoint constants and little-endian encoding helpers.

use ndarray::{Array1, Array2};

use crate::error::ENNError;

pub(crate) const FREEZE_MAGIC: &[u8; 8] = b"BAUXFRZ2";
pub(crate) const SNAPSHOT_VERSION: u64 = 2;

pub(crate) const MAX_BYTES: usize = 512 * 1024 * 1024;
pub(crate) const MAX_DIM: usize = 4_000_000;
pub(crate) const MAX_OBS: usize = 2_000_000;
pub(crate) const MAX_METRICS: usize = 4_096;
pub(crate) const MAX_REGIONS: usize = 4_096;
pub(crate) const MAX_PENDING: usize = 1_000_000;
pub(crate) const MAX_SOBOL: u64 = 64_000_000;
pub(crate) const MAX_TEXT: usize = 4_096;

pub(crate) fn bad_state(msg: impl Into<String>) -> ENNError {
    ENNError::InvalidParameter(msg.into())
}

#[inline]
pub(crate) fn write_header(buf: &mut Vec<u8>) {
    buf.extend_from_slice(FREEZE_MAGIC);
    write_word(buf, SNAPSHOT_VERSION);
}

#[inline]
pub(crate) fn seal_frame(buf: &mut Vec<u8>) {
    let tag = crate::artifact::blake3::hash(buf);
    buf.extend_from_slice(&tag);
}

#[inline]
pub(crate) fn write_byte(buf: &mut Vec<u8>, val: u8) {
    buf.push(val);
}

#[inline]
pub(crate) fn write_bool(buf: &mut Vec<u8>, val: bool) {
    buf.push(u8::from(val));
}

#[inline]
pub(crate) fn write_int(buf: &mut Vec<u8>, val: i32) {
    buf.extend_from_slice(&val.to_le_bytes());
}

#[inline]
pub(crate) fn write_uint(buf: &mut Vec<u8>, val: u32) {
    buf.extend_from_slice(&val.to_le_bytes());
}

#[inline]
pub(crate) fn write_word(buf: &mut Vec<u8>, val: u64) {
    buf.extend_from_slice(&val.to_le_bytes());
}

#[inline]
pub(crate) fn write_quad(buf: &mut Vec<u8>, val: u128) {
    buf.extend_from_slice(&val.to_le_bytes());
}

#[inline]
pub(crate) fn write_len(buf: &mut Vec<u8>, val: usize) {
    buf.extend_from_slice(&(val as u64).to_le_bytes());
}

#[inline]
pub(crate) fn write_real(buf: &mut Vec<u8>, val: f64) {
    buf.extend_from_slice(&val.to_bits().to_le_bytes());
}

pub(crate) fn write_slice(buf: &mut Vec<u8>, vals: &[f64]) {
    write_len(buf, vals.len());
    for &v in vals {
        write_real(buf, v);
    }
}

pub(crate) fn write_arr(buf: &mut Vec<u8>, arr: &Array1<f64>) {
    write_len(buf, arr.len());
    for &v in arr.iter() {
        write_real(buf, v);
    }
}

pub(crate) fn write_mat(buf: &mut Vec<u8>, mat: &Array2<f64>) {
    write_len(buf, mat.nrows());
    write_len(buf, mat.ncols());
    for row in mat.rows() {
        for &v in row.iter() {
            write_real(buf, v);
        }
    }
}
