//! Native C-ABI USearch FFI binding (`usearch-native` feature).

use std::ffi::{CStr, c_char, c_void};
use std::ptr;

use crate::error::IndexError;

const ERROR_LEN: usize = 512;

unsafe extern "C" {
    #[link_name = "baux_usearch_new"]
    fn baux_new(num_dim: usize, error: *mut c_char, error_capacity: usize) -> *mut c_void;
    #[link_name = "baux_usearch_destroy"]
    fn baux_destroy(handle: *mut c_void);
    #[link_name = "baux_usearch_reserve"]
    fn baux_reserve(
        handle: *mut c_void,
        capacity: usize,
        error: *mut c_char,
        error_capacity: usize,
    ) -> bool;
    #[link_name = "baux_usearch_add"]
    fn baux_add(
        handle: *mut c_void,
        key: u64,
        vector: *const f32,
        num_dim: usize,
        error: *mut c_char,
        error_capacity: usize,
    ) -> bool;
    #[link_name = "baux_usearch_search"]
    fn baux_search(
        handle: *const c_void,
        query: *const f32,
        num_dim: usize,
        wanted: usize,
        exact: bool,
        out_keys: *mut u64,
        out_capacity: usize,
        out_count: *mut usize,
        error: *mut c_char,
        error_capacity: usize,
    ) -> bool;
    #[link_name = "baux_usearch_expansion_search"]
    fn baux_search2(handle: *const c_void) -> usize;
    #[link_name = "baux_usearch_memory_usage"]
    fn baux_usage(handle: *const c_void) -> usize;
}

fn error_buffer(buffer: &[c_char], fallback: &str) -> IndexError {
    let message = unsafe { CStr::from_ptr(buffer.as_ptr()) }
        .to_string_lossy()
        .trim()
        .to_owned();
    if message.is_empty() {
        IndexError::InvalidParameter(fallback.to_string())
    } else {
        IndexError::InvalidParameter(message)
    }
}

fn call_bool(ok: bool, error: &[c_char], fallback: &str) -> Result<(), IndexError> {
    if ok {
        Ok(())
    } else {
        Err(error_buffer(error, fallback))
    }
}

pub(super) struct BackendIndex {
    handle: *mut c_void,
}

unsafe impl Send for BackendIndex {}

impl Drop for BackendIndex {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe { baux_destroy(self.handle) };
            self.handle = ptr::null_mut();
        }
    }
}

impl BackendIndex {
    pub(super) fn new(num_dim: usize) -> Result<Self, IndexError> {
        let mut error = [0 as c_char; ERROR_LEN];
        let handle = unsafe { baux_new(num_dim, error.as_mut_ptr(), error.len()) };
        if handle.is_null() {
            return Err(error_buffer(
                &error,
                "failed to construct the native USearch index",
            ));
        }
        Ok(Self { handle })
    }

    pub(super) fn reserve(&mut self, capacity: usize) -> Result<(), IndexError> {
        let mut error = [0 as c_char; ERROR_LEN];
        let ok = unsafe { baux_reserve(self.handle, capacity, error.as_mut_ptr(), error.len()) };
        call_bool(ok, &error, "failed to reserve native USearch capacity")
    }

    pub(super) fn add(&mut self, key: u64, vector: &[f32]) -> Result<(), IndexError> {
        let mut error = [0 as c_char; ERROR_LEN];
        let ok = unsafe {
            baux_add(
                self.handle,
                key,
                vector.as_ptr(),
                vector.len(),
                error.as_mut_ptr(),
                error.len(),
            )
        };
        call_bool(ok, &error, "failed to add a native USearch vector")
    }

    pub(super) fn search(
        &self,
        query: &[f32],
        wanted: usize,
        exact: bool,
    ) -> Result<Vec<u64>, IndexError> {
        let mut error = [0 as c_char; ERROR_LEN];
        let mut keys = vec![0u64; wanted];
        let mut count = 0usize;
        let ok = unsafe {
            baux_search(
                self.handle,
                query.as_ptr(),
                query.len(),
                wanted,
                exact,
                keys.as_mut_ptr(),
                keys.len(),
                &mut count,
                error.as_mut_ptr(),
                error.len(),
            )
        };
        call_bool(ok, &error, "native USearch search failed")?;
        keys.truncate(count);
        Ok(keys)
    }

    pub(super) fn expansion_search(&self) -> usize {
        unsafe { baux_search2(self.handle) }
    }

    pub(super) fn memory_bytes(&self) -> usize {
        unsafe { baux_usage(self.handle) }
    }
}
