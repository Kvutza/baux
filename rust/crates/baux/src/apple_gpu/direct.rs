//! Direct Metal compilation via the private `MTLCompiler` code-generation
//! service (the same entry point tinygrad drives): source string in, MTLB
//! library bytes out, at a fraction of driver-compile latency. Feature-
//! detected at runtime; callers fall back to driver compilation on failure.

use std::ffi::{CString, c_char, c_int, c_void};
use std::sync::{Mutex, OnceLock};

unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}

const LAZY: c_int = 1;
const REQ_COMPILE: c_int = 13;

type CreateFn = unsafe extern "C" fn(*const c_char) -> *mut c_void;
type BuildFn =
    unsafe extern "C" fn(*mut c_void, *mut c_void, c_int, *const u8, usize, *const c_void) -> ();

#[repr(C)]
struct Block {
    isa: *const c_void,
    flags: i32,
    reserved: i32,
    invoke: *const c_void,
    descriptor: *const c_void,
}

static RESULT: Mutex<Option<Result<Vec<u8>, String>>> = Mutex::new(None);

extern "C" fn on_compile(
    _block: *mut c_void,
    error: i32,
    data: *const u8,
    len: usize,
    msg: *const c_char,
) {
    let out = if error == 0 && !data.is_null() && len >= 16 {
        let reply = unsafe { std::slice::from_raw_parts(data, len) };
        let head = u32::from_le_bytes(reply[8..12].try_into().unwrap()) as usize;
        let warn = u32::from_le_bytes(reply[12..16].try_into().unwrap()) as usize;
        let off = head + warn;
        if off <= reply.len() {
            Ok(reply[off..].to_vec())
        } else {
            Err(String::from("MTLCompiler reply offset out of range"))
        }
    } else {
        let text = if msg.is_null() {
            String::from("MTLCompiler failed")
        } else {
            unsafe { std::ffi::CStr::from_ptr(msg) }
                .to_string_lossy()
                .into_owned()
        };
        Err(text)
    };
    if let Ok(mut slot) = RESULT.lock() {
        *slot = Some(out);
    }
}

fn sym<T>(lib: *mut c_void, name: &[u8]) -> Option<T> {
    let p = unsafe { dlsym(lib, name.as_ptr().cast()) };
    if p.is_null() {
        None
    } else {
        Some(unsafe { std::mem::transmute_copy(&p) })
    }
}

struct Svc {
    build: usize,
    isa: usize,
    handle: usize,
}

fn load_svc() -> Option<Svc> {
    let lib = unsafe {
        dlopen(
            c"/System/Library/PrivateFrameworks/MTLCompiler.framework/MTLCompiler".as_ptr(),
            LAZY,
        )
    };
    if lib.is_null() {
        return None;
    }
    let create: CreateFn = sym(lib, b"MTLCodeGenServiceCreate\0")?;
    let build: BuildFn = sym(lib, b"MTLCodeGenServiceBuildRequest\0")?;
    let sys = unsafe { dlopen(c"/usr/lib/libSystem.B.dylib".as_ptr(), LAZY) };
    let isa = if sys.is_null() {
        std::ptr::null()
    } else {
        unsafe { dlsym(sys, c"_NSConcreteStackBlock".as_ptr()) }
    };
    let handle = unsafe { create(c"baux".as_ptr()) };
    if handle.is_null() {
        return None;
    }
    Some(Svc {
        build: build as usize,
        isa: isa as usize,
        handle: handle as usize,
    })
}

fn svc() -> Option<&'static Svc> {
    static SVC: OnceLock<Option<Svc>> = OnceLock::new();
    SVC.get_or_init(load_svc).as_ref()
}

/// Compile MSL `src` to MTLB library bytes via the direct compiler service.
/// `Err` on any failure (framework absent, service error, bad reply).
pub fn compile_direct(src: &str) -> Result<Vec<u8>, String> {
    let Some(svc) = svc() else {
        return Err(String::from("MTLCompiler service unavailable"));
    };
    let build: BuildFn = unsafe { std::mem::transmute(svc.build) };
    let isa = svc.isa as *const c_void;
    let _ = std::fs::create_dir_all("/tmp/baux-mtl-modules");
    let params = CString::new(
        "-fno-fast-math -std=metal4.0 --driver-mode=metal -x metal \
         -fmodules-cache-path=\"/tmp/baux-mtl-modules\" -fno-caret-diagnostics",
    )
    .map_err(|e| e.to_string())?;
    let mut padded = src.as_bytes().to_vec();
    while (padded.len() + 1) % 4 != 0 {
        padded.push(0);
    }
    padded.push(0);
    let mut request = Vec::with_capacity(16 + padded.len() + params.as_bytes().len() + 1);
    request.extend_from_slice(&(padded.len() as u64).to_le_bytes());
    request.extend_from_slice(&((params.as_bytes().len() + 1) as u64).to_le_bytes());
    request.extend_from_slice(&padded);
    request.extend_from_slice(params.as_bytes());
    request.push(0);
    let block = Block {
        isa,
        flags: 0,
        reserved: 0,
        invoke: on_compile as *const c_void,
        descriptor: std::ptr::null(),
    };
    if let Ok(mut slot) = RESULT.lock() {
        *slot = None;
    }
    // SAFETY: the service handle was created by `service()`; the block lives
    // for the duration of the synchronous build call.
    unsafe {
        build(
            svc.handle as *mut c_void,
            std::ptr::null_mut(),
            REQ_COMPILE,
            request.as_ptr(),
            request.len(),
            &block as *const Block as *const c_void,
        );
    }
    let out = RESULT
        .lock()
        .map_err(|e| e.to_string())?
        .take()
        .ok_or("MTLCompiler returned without invoking callback")?;
    let lib = out?;
    if lib.len() < 8 || &lib[..4] != b"MTLB" || &lib[lib.len() - 4..] != b"ENDT" {
        return Err(String::from("MTLCompiler returned malformed library"));
    }
    Ok(lib)
}
