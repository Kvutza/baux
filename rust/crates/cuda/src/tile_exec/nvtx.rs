//! Optional zero-overhead NVTX3 range markers resolved dynamically from
//! `libnvToolsExt.so.1` so `nsys` and `ncu` display BAUX step and kernel
//! hierarchies natively with zero link-time dependency.

use std::ffi::{CString, c_char, c_int, c_void};
use std::sync::OnceLock;

type PushFn = unsafe extern "C" fn(*const c_char) -> c_int;
type PopFn = unsafe extern "C" fn() -> c_int;

struct NvtxApi {
    push: PushFn,
    pop: PopFn,
}

unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}

const RTLD_LAZY: c_int = 1;

fn load_api() -> Option<NvtxApi> {
    for lib in [c"libnvToolsExt.so.1", c"libnvToolsExt.so"] {
        // SAFETY: `lib` is a valid NUL-terminated static C string; `dlopen`
        // returns either NULL or a process-lifetime shared library handle.
        let handle = unsafe { dlopen(lib.as_ptr(), RTLD_LAZY) };
        if handle.is_null() {
            continue;
        }
        // SAFETY: `handle` is non-null from `dlopen`; both symbol names are
        // valid NUL-terminated C strings matching the NVTX3 C ABI.
        let (p_push, p_pop) = unsafe {
            (
                dlsym(handle, c"nvtxRangePushA".as_ptr()),
                dlsym(handle, c"nvtxRangePop".as_ptr()),
            )
        };
        if !p_push.is_null() && !p_pop.is_null() {
            // SAFETY: Non-null pointers returned by `dlsym` for `nvtxRangePushA`
            // and `nvtxRangePop` have the exact C function pointer signatures.
            let push: PushFn = unsafe { std::mem::transmute(p_push) };
            // SAFETY: Matches `int nvtxRangePop(void)` in NVTX3 C ABI.
            let pop: PopFn = unsafe { std::mem::transmute(p_pop) };
            return Some(NvtxApi { push, pop });
        }
    }
    None
}

fn api() -> Option<&'static NvtxApi> {
    static API: OnceLock<Option<NvtxApi>> = OnceLock::new();
    API.get_or_init(load_api).as_ref()
}

/// RAII NVTX3 range guard (no-op when `libnvToolsExt` is unavailable).
pub struct RangeGuard(bool);

impl Drop for RangeGuard {
    fn drop(&mut self) {
        if self.0
            && let Some(a) = api()
        {
            // SAFETY: Balanced with `nvtxRangePushA` called when constructing `self`.
            let _ = unsafe { (a.pop)() };
        }
    }
}

/// Push an NVTX3 range for the lexical lifetime of the returned guard.
pub fn range(label: &str) -> RangeGuard {
    let Some(a) = api() else {
        return RangeGuard(false);
    };
    let Ok(cs) = CString::new(label) else {
        return RangeGuard(false);
    };
    // SAFETY: `cs` is a valid NUL-terminated C string; `RangeGuard::drop`
    // pairs this push with `nvtxRangePop`.
    let _ = unsafe { (a.push)(cs.as_ptr()) };
    RangeGuard(true)
}
