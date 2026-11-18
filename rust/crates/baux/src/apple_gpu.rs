//! Shared Apple GPU runtime used by baux Metal backends.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

use metal::objc::{
    __send_message as send_message,
    runtime::{BOOL, Object, Sel, YES},
};
use metal::{Buffer, CommandQueue, ComputePipelineState, Device, Function, FunctionRef, Library};

mod archive;
mod encode;
pub use archive::*;
pub use encode::*;

static RUNTIME: OnceLock<Result<Arc<Runtime>, String>> = OnceLock::new();

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Target {
    G13,
    G14,
    G15,
    G16,
    Unknown,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DeviceInfo {
    pub name: String,
    pub target: Target,
}

pub fn device_info() -> Result<DeviceInfo, String> {
    Runtime::shared().map(|runtime| runtime.info().clone())
}

#[derive(Debug, Clone)]
pub struct MetalMemoryInfo {
    pub name: String,
    pub has_unified_memory: bool,
    pub recommended_max_working_set_size: u64,
    pub current_allocated_size: u64,
    pub max_buffer_length: u64,
}

pub fn memory_info() -> Result<MetalMemoryInfo, String> {
    metal::objc::rc::autoreleasepool(|| {
        let runtime = Runtime::shared()?;
        Ok(MetalMemoryInfo {
            name: runtime.device.name().to_owned(),
            has_unified_memory: runtime.device.has_unified_memory(),
            recommended_max_working_set_size: runtime.device.recommended_max_working_set_size(),
            current_allocated_size: runtime.device.current_allocated_size(),
            max_buffer_length: runtime.device.max_buffer_length(),
        })
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum MathMode {
    Fast,
    Safe,
    Precise,
}

impl MathMode {
    const fn is_fast(self) -> bool {
        matches!(self, Self::Fast)
    }

    const fn tag(self) -> &'static str {
        match self {
            Self::Fast => "true",
            Self::Safe => "safe",
            Self::Precise => "false",
        }
    }
}

type LibraryKey = (String, MathMode, Option<u64>);
type ShaderKey = (String, String);
type ArchiveBytes = Arc<[u8]>;

pub struct Runtime {
    pub device: Device,
    pub queue: CommandQueue,
    info: DeviceInfo,
    libraries: Mutex<HashMap<LibraryKey, Library>>,
    pipelines: Mutex<HashMap<ShaderKey, (ComputePipelineState, Function)>>,
    archives: Mutex<HashMap<ShaderKey, ArchiveBytes>>,
    captured: Mutex<HashSet<(PathBuf, String, String)>>,
    schedules: Mutex<HashMap<u64, usize>>,
}

impl Runtime {
    pub fn shared() -> Result<Arc<Self>, String> {
        RUNTIME
            .get_or_init(|| Self::new().map(Arc::new))
            .as_ref()
            .map(Arc::clone)
            .map_err(Clone::clone)
    }

    fn new() -> Result<Self, String> {
        trace("creating system default device");
        let device = Device::system_default().ok_or("no default Metal device found")?;
        trace("creating command queue");
        let name = device.name().to_string();
        let compact: String = name.chars().filter(|c| !c.is_whitespace()).collect();
        let target = if compact.starts_with("AppleM1") {
            Target::G13
        } else if compact.starts_with("AppleM2") {
            Target::G14
        } else if compact.starts_with("AppleM3") {
            Target::G15
        } else if compact.starts_with("AppleM4") {
            Target::G16
        } else {
            Target::Unknown
        };
        let info = DeviceInfo { target, name };
        let queue = device.new_command_queue();
        trace("runtime ready");
        Ok(Self {
            device,
            queue,
            info,
            libraries: Mutex::new(HashMap::new()),
            pipelines: Mutex::new(HashMap::new()),
            archives: Mutex::new(HashMap::new()),
            captured: Mutex::new(HashSet::new()),
            schedules: Mutex::new(HashMap::new()),
        })
    }

    pub fn info(&self) -> &DeviceInfo {
        &self.info
    }

    pub fn pipeline(
        &self,
        source: &str,
        label: &str,
        name: &str,
    ) -> Result<ComputePipelineState, String> {
        self.compile(
            source,
            label,
            name,
            MathMode::Fast,
            None,
            &[],
            PipeSpec::default(),
        )
    }

    pub fn precise(
        &self,
        source: &str,
        label: &str,
        name: &str,
    ) -> Result<ComputePipelineState, String> {
        self.compile(
            source,
            label,
            name,
            MathMode::Precise,
            None,
            &[],
            PipeSpec::default(),
        )
    }

    pub fn precise_spec(
        &self,
        source: &str,
        label: &str,
        name: &str,
        spec: PipeSpec,
    ) -> Result<ComputePipelineState, String> {
        self.compile(source, label, name, MathMode::Precise, None, &[], spec)
    }

    pub fn metal4_precise(
        &self,
        source: &str,
        label: &str,
        name: &str,
        bool_constants: &[(u64, bool)],
    ) -> Result<ComputePipelineState, String> {
        self.compile(
            source,
            label,
            name,
            MathMode::Precise,
            Some(4 << 16),
            bool_constants,
            PipeSpec::default(),
        )
    }

    pub fn metal4_spec(
        &self,
        source: &str,
        label: &str,
        name: &str,
        bool_constants: &[(u64, bool)],
        spec: PipeSpec,
    ) -> Result<ComputePipelineState, String> {
        self.compile(
            source,
            label,
            name,
            MathMode::Safe,
            Some(4 << 16),
            bool_constants,
            spec,
        )
    }

    pub fn metal4_pipeline(
        &self,
        source: &str,
        label: &str,
        name: &str,
        bool_constants: &[(u64, bool)],
    ) -> Result<ComputePipelineState, String> {
        self.compile(
            source,
            label,
            name,
            MathMode::Fast,
            Some(4 << 16),
            bool_constants,
            PipeSpec::default(),
        )
    }

    pub fn metal4_fast(
        &self,
        source: &str,
        label: &str,
        name: &str,
        spec: PipeSpec,
    ) -> Result<ComputePipelineState, String> {
        self.compile(
            source,
            label,
            name,
            MathMode::Fast,
            Some(4 << 16),
            &[],
            spec,
        )
    }

    /// Compile a Metal 4 fast-math pipeline and read its compiled binary
    /// archive register/spill metrics (`gpr_count`, `threadgroup_memory_bytes`,
    /// `spill_bytes`) in-process.
    pub fn metal4_audited(
        &self,
        source: &str,
        label: &str,
        name: &str,
        spec: PipeSpec,
    ) -> Result<(ComputePipelineState, Option<ArchiveMetrics>), String> {
        let pipe = self.metal4_fast(source, label, name, spec)?;
        let digest = baux::artifact::runs::digest(source.as_bytes());
        let func_tag = format!("{name}:true:Some(262144):{}", spec.tag());
        let cache_id = archive_key(&self.info.name, &digest, &[&func_tag]);
        let path = Path::new(".cache/baux/metal-archives").join(format!("{cache_id}.bin"));
        let metrics = std::fs::read(&path)
            .ok()
            .and_then(|bytes| archive_metrics(&bytes));
        Ok((pipe, metrics))
    }

    /// Compile a Metal 4 IEEE-safe (`MTLMathModeSafe`) pipeline and read its
    /// compiled binary archive metrics in-process, preserving `NaN`/`Inf`
    /// comparison and finiteness semantics.
    pub fn metal4_safe(
        &self,
        source: &str,
        label: &str,
        name: &str,
        spec: PipeSpec,
    ) -> Result<(ComputePipelineState, Option<ArchiveMetrics>), String> {
        let pipe = self.metal4_spec(source, label, name, &[], spec)?;
        let digest = baux::artifact::runs::digest(source.as_bytes());
        let func_tag = format!("{name}:safe:Some(262144):{}", spec.tag());
        let cache_id = archive_key(&self.info.name, &digest, &[&func_tag]);
        let path = Path::new(".cache/baux/metal-archives").join(format!("{cache_id}.bin"));
        let metrics = std::fs::read(&path)
            .ok()
            .and_then(|bytes| archive_metrics(&bytes));
        Ok((pipe, metrics))
    }

    #[allow(clippy::too_many_arguments)]
    fn compile(
        &self,
        source: &str,
        label: &str,
        name: &str,
        math: MathMode,
        language_version: Option<u64>,
        bool_constants: &[(u64, bool)],
        spec: PipeSpec,
    ) -> Result<ComputePipelineState, String> {
        let evidence = std::env::var_os("BAUX_GPU_EVIDENCE").map(PathBuf::from);
        if evidence
            .as_ref()
            .is_some_and(|path| path.as_os_str().is_empty())
        {
            return Err("BAUX_GPU_EVIDENCE must name a directory".into());
        }
        self.compile_spec(
            source,
            label,
            name,
            math,
            language_version,
            bool_constants,
            spec,
            evidence.as_deref(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn compile_at(
        &self,
        source: &str,
        label: &str,
        name: &str,
        fast: bool,
        language_version: Option<u64>,
        bool_constants: &[(u64, bool)],
        evidence: Option<&Path>,
    ) -> Result<ComputePipelineState, String> {
        let math = if fast {
            MathMode::Fast
        } else {
            MathMode::Precise
        };
        self.compile_spec(
            source,
            label,
            name,
            math,
            language_version,
            bool_constants,
            PipeSpec::default(),
            evidence,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn compile_spec(
        &self,
        source: &str,
        label: &str,
        name: &str,
        math: MathMode,
        language_version: Option<u64>,
        bool_constants: &[(u64, bool)],
        spec: PipeSpec,
        evidence: Option<&Path>,
    ) -> Result<ComputePipelineState, String> {
        let specialization = bool_constants
            .iter()
            .map(|(index, value)| format!("{index}={value}"))
            .collect::<Vec<_>>()
            .join(",");
        let key = (
            baux::artifact::runs::digest(source.as_bytes()),
            format!(
                "{name}:{}:{language_version:?}:{specialization}{}",
                math.tag(),
                spec.tag()
            ),
        );
        let cached_pipeline = self
            .pipelines
            .lock()
            .map_err(|_| "Apple GPU pipeline cache poisoned")?
            .get(&key)
            .map(|(pipeline, function)| (pipeline.to_owned(), function.to_owned()));
        if let Some((pipeline, function)) = cached_pipeline {
            if let Some(directory) = evidence {
                self.capture(
                    directory,
                    source,
                    name,
                    math.is_fast(),
                    language_version,
                    bool_constants,
                    &key,
                    &pipeline,
                    &function,
                )?;
            }
            return Ok(pipeline);
        }
        let library = self.load_library(source, label, name, math, language_version, &key.0)?;
        trace(&format!("resolving Metal function {name}"));
        let constants = (!bool_constants.is_empty()).then(|| {
            let constants = metal::FunctionConstantValues::new();
            for (index, value) in bool_constants {
                constants.set_constant_value_at_index(
                    (value as *const bool).cast(),
                    metal::MTLDataType::Bool,
                    *index,
                );
            }
            constants
        });
        let function = library
            .get_function(name, constants)
            .map_err(|error| format!("missing Metal kernel {name}: {error}"))?;
        trace(&format!("Metal function ready for {name}"));
        trace(&format!("creating Metal pipeline for {name}"));
        let cache_id = archive_key(&self.info.name, &key.0, &[&key.1]);
        let pipeline = load_spec(&self.device, &cache_id, &[function.as_ref()], spec)
            .and_then(|mut list| list.pop().ok_or_else(|| "empty pipeline list".into()))
            .map_err(|error| format!("Metal pipeline {name}: {error}"))?;
        trace(&format!("Metal pipeline ready for {name}"));
        if let Some(directory) = evidence {
            self.capture(
                directory,
                source,
                name,
                math.is_fast(),
                language_version,
                bool_constants,
                &key,
                &pipeline,
                &function,
            )?;
        }
        self.pipelines
            .lock()
            .map_err(|_| "Apple GPU pipeline cache poisoned")?
            .insert(key, (pipeline.to_owned(), function));
        Ok(pipeline)
    }

    fn load_library(
        &self,
        source: &str,
        label: &str,
        name: &str,
        math: MathMode,
        language_version: Option<u64>,
        digest: &str,
    ) -> Result<Library, String> {
        let library_key = (digest.to_owned(), math, language_version);
        let cached_library = self
            .libraries
            .lock()
            .map_err(|_| "Apple GPU library cache poisoned")?
            .get(&library_key)
            .map(ToOwned::to_owned);
        if let Some(library) = cached_library {
            return Ok(library);
        }
        trace(&format!("compiling Metal library for {name}"));
        let options = metal::CompileOptions::new();
        let set_math = Sel::register("setMathMode:");
        let set_fp = Sel::register("setMathFloatingPointFunctions:");
        let has_math: BOOL = unsafe {
            send_message::<Object, (Sel,), BOOL>(
                options.as_ref() as *const _ as *const Object,
                Sel::register("respondsToSelector:"),
                (set_math,),
            )
            .unwrap_or(metal::objc::runtime::NO)
        };
        if has_math == YES {
            // MTLMathModeSafe = 0, MTLMathModeFast = 2;
            // MTLMathFloatingPointFunctionsFast = 0, Precise = 1.
            let mode: i64 = if math.is_fast() { 2 } else { 0 };
            let fp_mode: i64 = if math == MathMode::Precise { 1 } else { 0 };
            unsafe {
                let _ = send_message::<Object, (i64,), ()>(
                    options.as_ref() as *const _ as *const Object,
                    set_math,
                    (mode,),
                );
                let _ = send_message::<Object, (i64,), ()>(
                    options.as_ref() as *const _ as *const Object,
                    set_fp,
                    (fp_mode,),
                );
            }
        } else {
            options.set_fast_math_enabled(math.is_fast());
        }
        if let Some(version) = language_version {
            unsafe {
                send_message::<Object, (u64,), ()>(
                    options.as_ref() as *const _ as *const Object,
                    Sel::register("setLanguageVersion:"),
                    (version,),
                )
                .map_err(|error| format!("{label} Metal language version: {error:?}"))?;
            }
        }
        let library = self
            .device
            .new_library_with_source(source, &options)
            .map_err(|error| format!("{label} Metal compile: {error}"))?;
        trace(&format!("Metal library ready for {name}"));
        self.libraries
            .lock()
            .map_err(|_| "Apple GPU library cache poisoned")?
            .insert(library_key, library.to_owned());
        Ok(library)
    }

    #[allow(clippy::too_many_arguments)]
    fn capture(
        &self,
        directory: &Path,
        source: &str,
        name: &str,
        fast: bool,
        version: Option<u64>,
        constants: &[(u64, bool)],
        key: &(String, String),
        pipeline: &ComputePipelineState,
        function: &FunctionRef,
    ) -> Result<(), String> {
        let mut captured = self
            .captured
            .lock()
            .map_err(|_| "Metal capture cache poisoned")?;
        let identity = (directory.to_owned(), key.0.clone(), key.1.clone());
        if captured.contains(&identity) {
            return Ok(());
        }
        let archive = {
            let mut archives = self
                .archives
                .lock()
                .map_err(|_| "Metal archive cache poisoned")?;
            if let Some(bytes) = archives.get(key) {
                Arc::clone(bytes)
            } else {
                let bytes: Arc<[u8]> =
                    serialize_cached(&self.device, &self.info.name, key, function, directory)?
                        .into();
                archives.insert(key.clone(), Arc::clone(&bytes));
                bytes
            }
        };
        let recipe = baux::artifact::gpu::Recipe {
            backend: baux::artifact::gpu::Backend::Metal,
            device: self.info.name.clone(),
            target: format!("{:?}", self.info.target),
            compiler: "Metal runtime compiler (MTLBinaryArchive)".into(),
            stage: baux::artifact::gpu::Stage::Compile,
            entry: name.into(),
            input_kind: baux::artifact::gpu::Kind::MetalSource,
            output_kind: Some(baux::artifact::gpu::Kind::NativeImage),
            options: vec![
                format!("fast_math_enabled={fast}"),
                format!("language_version={version:?}"),
                format!(
                    "max_total_threads_per_threadgroup={}",
                    pipeline.max_total_threads_per_threadgroup()
                ),
                format!(
                    "thread_execution_width={}",
                    pipeline.thread_execution_width()
                ),
                format!(
                    "static_threadgroup_memory_length={}",
                    pipeline.static_threadgroup_memory_length()
                ),
            ],
            constants: constants
                .iter()
                .map(|&(index, value)| baux::artifact::gpu::Constant {
                    index,
                    kind: "bool".into(),
                    bytes: vec![u8::from(value)],
                })
                .collect(),
        };
        baux::artifact::gpu::record(directory, &recipe, source.as_bytes(), Some(&archive))?;
        captured.insert(identity);
        Ok(())
    }

    pub fn buffer<T>(&self, elements: usize) -> Buffer {
        self.device.new_buffer(
            (elements.max(1) * size_of::<T>()) as u64,
            metal::MTLResourceOptions::StorageModeShared
                | metal::MTLResourceOptions::HazardTrackingModeTracked,
        )
    }

    pub fn private_buf<T>(&self, elements: usize) -> Buffer {
        self.device.new_buffer(
            (elements.max(1) * size_of::<T>()) as u64,
            metal::MTLResourceOptions::StorageModePrivate
                | metal::MTLResourceOptions::HazardTrackingModeTracked,
        )
    }

    pub fn buffer_with<T>(&self, values: &[T]) -> Buffer {
        if values.is_empty() {
            return self.buffer::<T>(1);
        }
        self.device.new_buffer_with_data(
            values.as_ptr().cast(),
            std::mem::size_of_val(values) as u64,
            metal::MTLResourceOptions::StorageModeShared
                | metal::MTLResourceOptions::HazardTrackingModeTracked,
        )
    }

    pub fn mmap_buffer(&self, file: &std::fs::File, offset: i64, bytes: usize) -> Option<Buffer> {
        use std::os::fd::AsRawFd;
        unsafe extern "C" {
            static _NSConcreteGlobalBlock: *const std::ffi::c_void;
            fn mmap(
                addr: *mut std::ffi::c_void,
                len: usize,
                prot: i32,
                flags: i32,
                fd: i32,
                offset: i64,
            ) -> *mut std::ffi::c_void;
            fn munmap(addr: *mut std::ffi::c_void, len: usize) -> i32;
        }
        #[repr(C)]
        struct BlockDescriptor {
            reserved: usize,
            size: usize,
        }
        #[repr(C)]
        struct GlobalBlock {
            isa: usize,
            flags: i32,
            reserved: i32,
            invoke: unsafe extern "C" fn(*const GlobalBlock, *mut std::ffi::c_void, usize),
            descriptor: usize,
        }
        unsafe extern "C" fn unmap_invoke(
            _block: *const GlobalBlock,
            ptr: *mut std::ffi::c_void,
            len: usize,
        ) {
            unsafe {
                let _ = munmap(ptr, len);
            }
        }
        static DESCRIPTOR: BlockDescriptor = BlockDescriptor {
            reserved: 0,
            size: std::mem::size_of::<GlobalBlock>(),
        };
        static DEALLOCATOR: OnceLock<GlobalBlock> = OnceLock::new();
        let aligned = bytes.next_multiple_of(16_384);
        if aligned == 0 || offset % 16_384 != 0 {
            return None;
        }
        let ptr = unsafe {
            mmap(
                std::ptr::null_mut(),
                aligned,
                0x03,
                0x0002,
                file.as_raw_fd(),
                offset,
            )
        };
        if ptr.is_null() || ptr == usize::MAX as *mut std::ffi::c_void {
            return None;
        }
        let block = DEALLOCATOR.get_or_init(|| GlobalBlock {
            isa: std::ptr::addr_of!(_NSConcreteGlobalBlock) as usize,
            flags: 1 << 28,
            reserved: 0,
            invoke: unmap_invoke,
            descriptor: std::ptr::addr_of!(DESCRIPTOR) as usize,
        });
        let buf = self.device.new_buffer_with_bytes_no_copy(
            ptr,
            aligned as u64,
            metal::MTLResourceOptions::StorageModeShared
                | metal::MTLResourceOptions::HazardTrackingModeTracked,
            Some(unsafe { &*(block as *const GlobalBlock).cast() }),
        );
        if buf.length() == aligned as u64 {
            Some(buf)
        } else {
            unsafe {
                let _ = munmap(ptr, aligned);
            }
            None
        }
    }

    pub fn race<F>(
        &self,
        family: &str,
        shape: &[usize],
        candidates: usize,
        rounds: usize,
        mut evaluate: F,
    ) -> Result<usize, String>
    where
        F: FnMut(usize) -> Result<Option<std::time::Duration>, String>,
    {
        let mut hasher = std::hash::DefaultHasher::new();
        std::hash::Hash::hash(&format!("{family}:{shape:?}"), &mut hasher);
        let key = std::hash::Hasher::finish(&hasher);
        if let Some(choice) = self
            .schedules
            .lock()
            .map_err(|_| "Apple GPU schedule cache poisoned")?
            .get(&key)
        {
            return Ok(*choice);
        }
        if candidates == 0 || rounds == 0 {
            return Err("Apple GPU race must have candidates and rounds".to_string());
        }
        let mut times = vec![Vec::with_capacity(rounds); candidates];
        let mut valid = vec![true; candidates];
        for round in 0..rounds {
            for offset in 0..candidates {
                let candidate = (round + offset) % candidates;
                if !valid[candidate] {
                    continue;
                }
                if let Some(elapsed) = evaluate(candidate)? {
                    times[candidate].push(elapsed);
                } else {
                    valid[candidate] = false;
                    times[candidate].clear();
                }
            }
        }
        let mut best = None;
        for (candidate, elapsed) in times.iter_mut().enumerate() {
            if !valid[candidate] || elapsed.is_empty() {
                continue;
            }
            elapsed.sort_unstable();
            let median = elapsed[elapsed.len() / 2];
            if best.is_none_or(|(_, current)| median < current) {
                best = Some((candidate, median));
            }
        }
        let choice = best
            .map(|(candidate, _)| candidate)
            .ok_or_else(|| format!("no valid Apple GPU race for {family} {shape:?}"))?;
        self.schedules
            .lock()
            .map_err(|_| "Apple GPU schedule cache poisoned")?
            .insert(key, choice);
        Ok(choice)
    }
}

#[cfg(test)]
#[path = "ir_metal.rs"]
mod ir_metal;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_buffers() {
        let runtime = match Runtime::shared() {
            Ok(runtime) => runtime,
            Err(error) if error.contains("no default Metal device found") => return,
            Err(error) => panic!("{error}"),
        };
        let info = match device_info() {
            Ok(info) => info,
            Err(error) if error.contains("no default Metal device found") => return,
            Err(error) => panic!("{error}"),
        };
        assert_eq!(info, runtime.info().clone());
        let source = "kernel void copy_one(device uint *x [[buffer(0)]]) { x[0] = x[0]; }";
        let first = runtime.pipeline(source, "test", "copy_one").unwrap();
        let second = runtime.pipeline(source, "test", "copy_one").unwrap();
        assert_eq!(
            first.thread_execution_width(),
            second.thread_execution_width()
        );
        let buf = runtime.buffer::<u32>(4);
        assert!(buf.length() >= 16);
        assert!(buffer_slice::<u32>(&buf, 0).unwrap().is_empty());
        assert!(slice_mut::<u32>(&buf, 0).unwrap().is_empty());
        let mutable = slice_mut::<u32>(&buf, 4).unwrap();
        mutable.copy_from_slice(&[10, 20, 30, 40]);
        assert_eq!(buffer_slice::<u32>(&buf, 4).unwrap(), &[10, 20, 30, 40]);
        let over = (buf.length() as usize / size_of::<u32>()) + 1;
        assert!(buffer_slice::<u32>(&buf, over).is_err());
        assert!(slice_mut::<u32>(&buf, over).is_err());
        assert!(runtime.buffer_with(&[1u32, 2, 3]).length() >= 12);
        let command = runtime.queue.new_command_buffer();
        let encoder = command.new_compute_command_encoder();
        barrier_buffers(&encoder);
        encoder.end_encoding();

        let runtime = Runtime::new().unwrap();
        let directory = tempfile::tempdir().unwrap();
        let source = "#include <metal_stdlib>\nusing namespace metal;\nconstant bool enabled \
                      [[function_constant(0)]];\nkernel void capture_probe(device uint *x \
                      [[buffer(0)]]) { x[0] = enabled ? 7u : 11u; }";
        runtime
            .compile_at(
                source,
                "capture",
                "capture_probe",
                true,
                None,
                &[(0, true)],
                None,
            )
            .unwrap();
        let warm = Runtime::new().unwrap();
        let warm_pipe = warm
            .compile_at(
                source,
                "capture",
                "capture_probe",
                true,
                None,
                &[(0, true)],
                None,
            )
            .unwrap();
        assert_eq!(warm_pipe.thread_execution_width(), 32);
        for _ in 0..2 {
            runtime
                .compile_at(
                    source,
                    "capture",
                    "capture_probe",
                    true,
                    None,
                    &[(0, true)],
                    Some(directory.path()),
                )
                .unwrap();
        }
        let records = baux::artifact::gpu::records(directory.path()).unwrap();
        assert_eq!(
            records.len(),
            1,
            "cache hits are captured once per destination"
        );
        assert_eq!(
            records[0].1.input.sha256,
            baux::artifact::runs::digest(source.as_bytes())
        );
        assert_eq!(
            records[0].1.recipe.output_kind,
            Some(baux::artifact::gpu::Kind::NativeImage)
        );
        let output_blob = records[0]
            .1
            .output
            .as_ref()
            .expect("MTLBinaryArchive captures native Apple GPU binary");
        let output_bytes = std::fs::read(
            directory
                .path()
                .join("blobs")
                .join(format!("{}.bin", output_blob.sha256)),
        )
        .unwrap();
        let metrics = archive_metrics(&output_bytes)
            .expect("captured MTLBinaryArchive contains Apple GPU hardware metadata");
        assert!(metrics.text_bytes > 0);
        assert!(metrics.gpr_count > 0);
        assert_eq!(metrics.spill_bytes, 0);
        assert_eq!(records[0].1.recipe.constants[0].bytes, [1]);
        runtime
            .compile_at(
                source,
                "capture",
                "capture_probe",
                true,
                None,
                &[(0, false)],
                Some(directory.path()),
            )
            .unwrap();
        runtime
            .compile_at(
                source,
                "capture",
                "capture_probe",
                false,
                None,
                &[(0, true)],
                Some(directory.path()),
            )
            .unwrap();
        assert_eq!(
            baux::artifact::gpu::records(directory.path())
                .unwrap()
                .len(),
            3
        );
        let second = tempfile::tempdir().unwrap();
        runtime
            .compile_at(
                source,
                "capture",
                "capture_probe",
                true,
                None,
                &[(0, true)],
                Some(second.path()),
            )
            .unwrap();
        assert_eq!(
            baux::artifact::gpu::records(second.path()).unwrap()[0].0.id,
            records[0].0.id
        );
        let invalid = tempfile::tempdir().unwrap();
        assert!(
            runtime
                .compile_at(
                    "not Metal source",
                    "capture",
                    "missing",
                    true,
                    None,
                    &[],
                    Some(invalid.path())
                )
                .is_err()
        );
        assert!(
            baux::artifact::gpu::records(invalid.path())
                .unwrap()
                .is_empty()
        );
    }
}
