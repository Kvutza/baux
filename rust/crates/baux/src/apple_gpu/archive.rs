use std::cell::Cell;
use std::path::Path;

use metal::foreign_types::ForeignType;
use metal::objc::{
    __send_message as send_message,
    rc::autoreleasepool,
    runtime::{BOOL, Class, Object, Sel, YES},
};
use metal::{ComputePipelineState, Device, FunctionRef};

mod metrics;
pub use metrics::{ArchiveMetrics, archive_metrics};

thread_local! {
    static ARCHIVE_COUNTER: Cell<u64> = const { Cell::new(0) };
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct PipeSpec {
    pub simd_multiple: bool,
    pub max_threads: u64,
    pub immutable_mask: u32,
}

impl PipeSpec {
    pub const fn is_default(self) -> bool {
        !self.simd_multiple && self.max_threads == 0 && self.immutable_mask == 0
    }

    pub fn tag(self) -> String {
        if self.is_default() {
            String::new()
        } else {
            format!(
                ":sm={}:mt={}:im={:x}",
                u8::from(self.simd_multiple),
                self.max_threads,
                self.immutable_mask
            )
        }
    }
}

pub fn archive_key(device_name: &str, source_digest: &str, specs: &[&str]) -> String {
    baux::artifact::runs::digest(
        format!("v1:{device_name}:{source_digest}:{}", specs.join(";")).as_bytes(),
    )
}

fn temp_path(directory: &Path, prefix: &str) -> std::path::PathBuf {
    let count = ARCHIVE_COUNTER.with(|c| {
        let v = c.get();
        c.set(v + 1);
        v
    });
    directory.join(format!(
        ".{prefix}-{:?}-{}-{count}.tmp",
        std::thread::current().id(),
        std::process::id(),
    ))
}

pub fn load_pipelines(
    device: &Device,
    cache_id: &str,
    functions: &[&FunctionRef],
) -> Result<Vec<ComputePipelineState>, String> {
    load_spec(device, cache_id, functions, PipeSpec::default())
}

pub fn load_spec(
    device: &Device,
    cache_id: &str,
    functions: &[&FunctionRef],
    spec: PipeSpec,
) -> Result<Vec<ComputePipelineState>, String> {
    if functions.is_empty() {
        return Ok(Vec::new());
    }
    let cache_dir = Path::new(".cache/baux/metal-archives");
    let cache_path = cache_dir.join(format!("{cache_id}.bin"));
    if let Ok(pipelines) = autoreleasepool(|| {
        if cache_path
            .metadata()
            .is_ok_and(|m| m.is_file() && m.len() > 0)
            && let Some(path_str) = cache_path.to_str()
            && let Ok(warm) =
                unsafe { build_archived(device, Some(path_str), None, functions, spec) }
        {
            return Ok(warm);
        }
        let tmp = std::fs::create_dir_all(cache_dir)
            .ok()
            .map(|()| temp_path(cache_dir, cache_id));
        let cold = unsafe { build_archived(device, None, tmp.as_deref(), functions, spec) };
        if let Some(tmp_path) = &tmp {
            if cold.is_ok() && tmp_path.exists() {
                let _ = std::fs::rename(tmp_path, &cache_path);
            }
            let _ = std::fs::remove_file(tmp_path);
        }
        cold
    }) {
        return Ok(pipelines);
    }
    functions
        .iter()
        .map(|f| {
            if spec.is_default() {
                device
                    .new_compute_pipeline_state_with_function(f)
                    .map_err(|error| format!("Metal pipeline: {error}"))
            } else {
                autoreleasepool(|| unsafe { direct_pipeline(device, f, spec) })
            }
        })
        .collect()
}

pub fn serialize_cached(
    device: &Device,
    device_name: &str,
    key: &(String, String),
    function: &FunctionRef,
    directory: &Path,
) -> Result<Vec<u8>, String> {
    let cache_id = archive_key(device_name, &key.0, &[&key.1]);
    let cache_dir = Path::new(".cache/baux/metal-archives");
    let cache_path = cache_dir.join(format!("{cache_id}.bin"));
    if let Ok(bytes) = std::fs::read(&cache_path)
        && !bytes.is_empty()
    {
        return Ok(bytes);
    }
    let bytes = serialize_archive(device, function, directory)?;
    if std::fs::create_dir_all(cache_dir).is_ok() {
        let tmp = temp_path(cache_dir, &cache_id);
        if std::fs::write(&tmp, &bytes).is_ok() {
            let _ = std::fs::rename(&tmp, &cache_path);
            let _ = std::fs::remove_file(&tmp);
        }
    }
    Ok(bytes)
}

fn serialize_archive(
    device: &Device,
    function: &FunctionRef,
    directory: &Path,
) -> Result<Vec<u8>, String> {
    std::fs::create_dir_all(directory)
        .map_err(|error| format!("create {}: {error}", directory.display()))?;
    let temporary = temp_path(directory, "metal-archive");
    let path_str = temporary
        .to_str()
        .ok_or("Metal archive temporary path is not valid UTF-8")?;
    let result = autoreleasepool(|| unsafe { write_archive(device, function, path_str) });
    let read_result = result.and_then(|()| {
        std::fs::read(&temporary).map_err(|error| format!("read {}: {error}", temporary.display()))
    });
    let _ = std::fs::remove_file(&temporary);
    read_result
}

unsafe fn release_obj(object: *mut Object) {
    let _ = unsafe { send_message::<Object, (), ()>(object, Sel::register("release"), ()) };
}

unsafe fn pipe_descriptor(function: &FunctionRef, spec: PipeSpec) -> Result<*mut Object, String> {
    let cls = Class::get("MTLComputePipelineDescriptor")
        .ok_or("MTLComputePipelineDescriptor unavailable")?;
    let desc = unsafe { send_message::<Class, (), *mut Object>(cls, Sel::register("new"), ()) }
        .ok()
        .filter(|ptr| !ptr.is_null())
        .ok_or_else(|| "MTLComputePipelineDescriptor returned nil".to_string())?;
    let _ = unsafe {
        send_message::<Object, (*const Object,), ()>(
            desc,
            Sel::register("setComputeFunction:"),
            (function as *const FunctionRef as *const Object,),
        )
    };
    if spec.simd_multiple {
        let _ = unsafe {
            send_message::<Object, (BOOL,), ()>(
                desc,
                Sel::register("setThreadGroupSizeIsMultipleOfThreadExecutionWidth:"),
                (YES,),
            )
        };
    }
    if spec.max_threads > 0 {
        let _ = unsafe {
            send_message::<Object, (u64,), ()>(
                desc,
                Sel::register("setMaxTotalThreadsPerThreadgroup:"),
                (spec.max_threads,),
            )
        };
    }
    if spec.immutable_mask != 0
        && let Ok(buffers) =
            unsafe { send_message::<Object, (), *mut Object>(desc, Sel::register("buffers"), ()) }
        && !buffers.is_null()
    {
        for slot in 0..32u64 {
            if (spec.immutable_mask >> slot) & 1 != 0
                && let Ok(buf_desc) = unsafe {
                    send_message::<Object, (u64,), *mut Object>(
                        buffers,
                        Sel::register("objectAtIndexedSubscript:"),
                        (slot,),
                    )
                }
                && !buf_desc.is_null()
            {
                // MTLMutabilityImmutable = 2
                let _ = unsafe {
                    send_message::<Object, (u64,), ()>(
                        buf_desc,
                        Sel::register("setMutability:"),
                        (2u64,),
                    )
                };
            }
        }
    }
    Ok(desc)
}

unsafe fn direct_pipeline(
    device: &Device,
    function: &FunctionRef,
    spec: PipeSpec,
) -> Result<ComputePipelineState, String> {
    let desc = unsafe { pipe_descriptor(function, spec)? };
    let mut error_obj: *mut Object = std::ptr::null_mut();
    let pipeline = unsafe {
        send_message::<Object, (*mut Object, u64, *mut *mut Object, *mut *mut Object), *mut Object>(
            device.as_ref() as *const _ as *const Object,
            Sel::register("newComputePipelineStateWithDescriptor:options:reflection:error:"),
            (desc, 0u64, std::ptr::null_mut(), &mut error_obj),
        )
    };
    unsafe { release_obj(desc) };
    let ptr = pipeline
        .ok()
        .filter(|ptr| !ptr.is_null())
        .ok_or_else(|| "newComputePipelineStateWithDescriptor failed".to_string())?;
    Ok(unsafe { ComputePipelineState::from_ptr(ptr.cast()) })
}

unsafe fn build_archived(
    device: &Device,
    open_path: Option<&str>,
    save_tmp: Option<&Path>,
    functions: &[&FunctionRef],
    spec: PipeSpec,
) -> Result<Vec<ComputePipelineState>, String> {
    let archive = unsafe { create_archive(device, open_path)? };
    let result = (|| unsafe {
        if open_path.is_none() {
            for function in functions {
                add_function(archive, function, spec)?;
            }
            if let Some(tmp_str) = save_tmp.and_then(Path::to_str) {
                let _ = save_url(archive, tmp_str);
            }
        }
        functions
            .iter()
            .map(|function| archive_pipeline(device, archive, function, spec))
            .collect()
    })();
    unsafe { release_obj(archive) };
    result
}

unsafe fn write_archive(
    device: &Device,
    function: &FunctionRef,
    path_str: &str,
) -> Result<(), String> {
    let archive = unsafe { create_archive(device, None)? };
    let result = unsafe {
        add_function(archive, function, PipeSpec::default())
            .and_then(|()| save_url(archive, path_str))
    };
    unsafe { release_obj(archive) };
    result
}

unsafe fn create_archive(device: &Device, url_path: Option<&str>) -> Result<*mut Object, String> {
    let cls =
        Class::get("MTLBinaryArchiveDescriptor").ok_or("MTLBinaryArchiveDescriptor unavailable")?;
    let desc = unsafe { send_message::<Class, (), *mut Object>(cls, Sel::register("new"), ()) }
        .ok()
        .filter(|ptr| !ptr.is_null())
        .ok_or_else(|| "MTLBinaryArchiveDescriptor returned nil".to_string())?;
    if let Some(path_str) = url_path {
        let ns_url = unsafe { file_url(path_str) }.inspect_err(|_| unsafe { release_obj(desc) })?;
        let _ = unsafe {
            send_message::<Object, (*mut Object,), ()>(desc, Sel::register("setUrl:"), (ns_url,))
        };
        unsafe { release_obj(ns_url) };
    }
    let mut error_obj: *mut Object = std::ptr::null_mut();
    let archive = unsafe {
        send_message::<Object, (*mut Object, *mut *mut Object), *mut Object>(
            device.as_ref() as *const _ as *const Object,
            Sel::register("newBinaryArchiveWithDescriptor:error:"),
            (desc, &mut error_obj),
        )
    };
    unsafe { release_obj(desc) };
    archive
        .ok()
        .filter(|ptr| !ptr.is_null())
        .ok_or_else(|| "MTLDevice newBinaryArchiveWithDescriptor failed".into())
}

unsafe fn add_function(
    archive: *mut Object,
    function: &FunctionRef,
    spec: PipeSpec,
) -> Result<(), String> {
    let desc = unsafe { pipe_descriptor(function, spec)? };
    let mut error_obj: *mut Object = std::ptr::null_mut();
    let added = unsafe {
        send_message::<Object, (*mut Object, *mut *mut Object), BOOL>(
            archive,
            Sel::register("addComputePipelineFunctionsWithDescriptor:error:"),
            (desc, &mut error_obj),
        )
    };
    unsafe { release_obj(desc) };
    if matches!(added, Ok(YES)) {
        Ok(())
    } else {
        Err("MTLBinaryArchive addComputePipelineFunctionsWithDescriptor failed".into())
    }
}

unsafe fn archive_pipeline(
    device: &Device,
    archive: *mut Object,
    function: &FunctionRef,
    spec: PipeSpec,
) -> Result<ComputePipelineState, String> {
    let desc = unsafe { pipe_descriptor(function, spec)? };
    if let Some(array_cls) = Class::get("NSArray")
        && let Ok(alloc) =
            unsafe { send_message::<Class, (), *mut Object>(array_cls, Sel::register("alloc"), ()) }
        && !alloc.is_null()
    {
        let objects: [*mut Object; 1] = [archive];
        if let Ok(archives) = unsafe {
            send_message::<Object, (*const *mut Object, usize), *mut Object>(
                alloc,
                Sel::register("initWithObjects:count:"),
                (objects.as_ptr(), 1usize),
            )
        } && !archives.is_null()
        {
            let _ = unsafe {
                send_message::<Object, (*mut Object,), ()>(
                    desc,
                    Sel::register("setBinaryArchives:"),
                    (archives,),
                )
            };
            unsafe { release_obj(archives) };
        }
    }
    let mut error_obj: *mut Object = std::ptr::null_mut();
    let pipeline = unsafe {
        send_message::<Object, (*mut Object, u64, *mut *mut Object, *mut *mut Object), *mut Object>(
            device.as_ref() as *const _ as *const Object,
            Sel::register("newComputePipelineStateWithDescriptor:options:reflection:error:"),
            (desc, 0u64, std::ptr::null_mut(), &mut error_obj),
        )
    };
    unsafe { release_obj(desc) };
    let ptr = pipeline
        .ok()
        .filter(|ptr| !ptr.is_null())
        .ok_or_else(|| "newComputePipelineStateWithDescriptor failed".to_string())?;
    Ok(unsafe { ComputePipelineState::from_ptr(ptr.cast()) })
}

unsafe fn file_url(path_str: &str) -> Result<*mut Object, String> {
    let absolute;
    let resolved = if Path::new(path_str).is_relative()
        && let Ok(cwd) = std::env::current_dir()
        && let Some(full) = cwd.join(path_str).to_str().map(str::to_owned)
    {
        absolute = full;
        absolute.as_str()
    } else {
        path_str
    };
    let str_cls = Class::get("NSString").ok_or("NSString unavailable")?;
    let str_alloc =
        unsafe { send_message::<Class, (), *mut Object>(str_cls, Sel::register("alloc"), ()) }
            .map_err(|error| format!("NSString alloc: {error:?}"))?;
    let ns_str = unsafe {
        send_message::<Object, (*const u8, usize, usize), *mut Object>(
            str_alloc,
            Sel::register("initWithBytes:length:encoding:"),
            (resolved.as_ptr(), resolved.len(), 4usize),
        )
    }
    .map_err(|error| format!("NSString initWithBytes: {error:?}"))?;
    let url_cls = Class::get("NSURL").ok_or("NSURL unavailable")?;
    let url_alloc =
        unsafe { send_message::<Class, (), *mut Object>(url_cls, Sel::register("alloc"), ()) }
            .map_err(|error| format!("NSURL alloc: {error:?}"))?;
    let ns_url = unsafe {
        send_message::<Object, (*mut Object,), *mut Object>(
            url_alloc,
            Sel::register("initFileURLWithPath:"),
            (ns_str,),
        )
    };
    unsafe { release_obj(ns_str) };
    ns_url
        .ok()
        .filter(|ptr| !ptr.is_null())
        .ok_or_else(|| "NSURL initFileURLWithPath failed".into())
}

unsafe fn save_url(archive: *mut Object, path_str: &str) -> Result<(), String> {
    let ns_url = unsafe { file_url(path_str)? };
    let mut error_obj: *mut Object = std::ptr::null_mut();
    let serialized = unsafe {
        send_message::<Object, (*mut Object, *mut *mut Object), BOOL>(
            archive,
            Sel::register("serializeToURL:error:"),
            (ns_url, &mut error_obj),
        )
    };
    unsafe { release_obj(ns_url) };
    if matches!(serialized, Ok(YES)) {
        Ok(())
    } else {
        Err("MTLBinaryArchive serializeToURL failed".into())
    }
}
