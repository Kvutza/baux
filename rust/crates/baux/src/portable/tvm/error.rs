//! Raw TVM FFI byte slice and error-object ABI layouts.

use std::ffi::{c_char, c_void};
use std::ptr::NonNull;

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct RawBytes {
    pub(crate) data: *const c_char,
    pub(crate) size: usize,
}

#[repr(C)]
struct RawObject {
    references: u64,
    type_index: i32,
    padding: u32,
    deleter: usize,
}

#[repr(C)]
struct RawErrorCell {
    kind: RawBytes,
    message: RawBytes,
    backtrace: RawBytes,
    update_backtrace: usize,
    cause: *mut c_void,
    context: *mut c_void,
}

#[repr(C)]
struct RawError {
    object: RawObject,
    cell: RawErrorCell,
}

pub(super) unsafe fn read_message(pointer: NonNull<c_void>, code: i32) -> String {
    // The pinned ABI lays the public Error cell directly after its public
    // object header. Its byte arrays remain valid until the final decref.
    let error = unsafe { pointer.cast::<RawError>().as_ref() };
    let bytes = error.cell.message;
    if bytes.data.is_null() {
        format!("status {code}")
    } else {
        let slice = unsafe { std::slice::from_raw_parts(bytes.data.cast(), bytes.size) };
        String::from_utf8_lossy(slice).into_owned()
    }
}
