//! Pure-Rust NVIDIA `tileiras` binary Tile IR assembler, audited `CUmodule`
//! loader, and single-allocation FBIP [`CudaArena`] backed by
//! `baux_opt::semantics::arena::ArenaPlan::solve_tlsf`.
//!
//! Zero C++ CUDA strings, zero `nvcc`, and zero `nvrtc`: binary `.tileir`
//! bytecode emitted by `baux_opt::semantics::ir::tileir` is assembled straight
//! to `.cubin` ELF via `tileiras` and verified through the CUDA driver's `0 B`
//! local-memory spill gate before execution.

use std::collections::HashMap;
use std::ffi::{CString, c_void};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use baux_opt::semantics::arena::{ARENA_ALIGN, ArenaLane, ArenaPlan, LiveSpan};
use baux_opt::semantics::bayes_op::lower::{MhcCfg, lower_mhc};
use baux_opt::semantics::bayes_op::{
    GraphSpec, HeadKind, LrSchedule, ModelConfig, OptMode, ProxCfg, ProxShape, PullMode, StepShape,
    TrainCfg, canonical_train, lower_boep, lower_eval, lower_prox, lower_train, schedule_eta,
    to_bpb,
};
use baux_opt::semantics::ir::tileir::{self, TileIrVersion, supports_tileir};
use baux_opt::semantics::ir::uop::{Access, DType, Dim, KernelSpec, Program, TileSchedule};
use baux_opt::semantics::ir::{ReduceOp, belief, bo, cpu, krig, ops};
use baux_opt::semantics::optimizer::krig::{KrigKernel, LocalKrig};
use baux_opt::semantics::plan::{CompiledPlan, PlanOp};
use baux_opt::semantics::target::{
    BoundStep, Cpu, PersistentMap, State, StorageRef, Target, resolve_plan,
};
use cuda_core::{CudaContext, CudaStream, DeviceBuffer, IntoResult, sys};
use half::f16;
use sha2::{Digest, Sha256};

use crate::capture::{CudaResult, cuda_error, read_prefix, upload};
use crate::graph::CudaGraph;

pub(crate) fn fill_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        s = s.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = s;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        let u = ((z >> 40) as f32) * (1.0 / ((1u32 << 24) as f32));
        out.push((u * 2.0 - 1.0) * scale);
    }
    out
}

const ENV_TILEIRAS: &str = "CUTILE_TILEIRAS_PATH";
const ENV_TOOLKIT: &str = "CUDA_TOOLKIT_PATH";
const ENV_CUDAHOME: &str = "CUDA_HOME";
const ENV_CACHE: &str = "TILEIR_CACHE_DIR";
const DEFAULT_BIN: &str = "/usr/local/cuda/bin/tileiras";
const ELF_MAGIC: [u8; 4] = *b"\x7fELF";
const MAX_WORKERS: usize = 16;

type CubinKey = (u32, [u8; 32]);

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);
static CUBIN_MEM: OnceLock<Mutex<HashMap<CubinKey, Arc<[u8]>>>> = OnceLock::new();
static TOOL_TAG: OnceLock<String> = OnceLock::new();

fn cubin_mem() -> &'static Mutex<HashMap<CubinKey, Arc<[u8]>>> {
    CUBIN_MEM.get_or_init(|| Mutex::new(HashMap::new()))
}

fn cache_dir() -> Option<PathBuf> {
    std::env::var_os(ENV_CACHE)
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
}

fn tool_tag(bin: &Path) -> &'static str {
    TOOL_TAG
        .get_or_init(|| {
            let Ok(out) = Command::new(bin).arg("--version").output() else {
                return String::new();
            };
            let stdout = String::from_utf8_lossy(&out.stdout);
            let text = if stdout.trim().is_empty() {
                String::from_utf8_lossy(&out.stderr)
            } else {
                stdout
            };
            text.trim().to_string()
        })
        .as_str()
}

fn cubin_key(tag: &str, sm: u32, bytecode: &[u8]) -> CubinKey {
    let mut h = Sha256::new();
    h.update(tag.as_bytes());
    h.update([0u8]);
    h.update(sm.to_le_bytes());
    h.update(bytecode);
    (sm, h.finalize().into())
}

fn cubin_path(dir: &Path, key: &CubinKey) -> PathBuf {
    let mut hex = String::with_capacity(64);
    for b in key.1 {
        use std::fmt::Write;
        let _ = write!(&mut hex, "{b:02x}");
    }
    dir.join(format!("sm_{}_{hex}.cubin", key.0))
}

fn read_cached(dir: Option<&Path>, key: &CubinKey) -> Option<Arc<[u8]>> {
    if let Ok(guard) = cubin_mem().lock()
        && let Some(hit) = guard.get(key)
    {
        return Some(Arc::clone(hit));
    }
    let path = cubin_path(dir?, key);
    let bytes = std::fs::read(&path).ok()?;
    if bytes.len() < ELF_MAGIC.len() || bytes[..ELF_MAGIC.len()] != ELF_MAGIC {
        return None;
    }
    let arc: Arc<[u8]> = Arc::from(bytes);
    if let Ok(mut guard) = cubin_mem().lock() {
        guard.insert(*key, Arc::clone(&arc));
    }
    Some(arc)
}

fn store_cached(dir: Option<&Path>, key: CubinKey, cubin: Vec<u8>) -> Arc<[u8]> {
    if let Some(root) = dir
        && cubin.len() >= ELF_MAGIC.len()
        && cubin[..ELF_MAGIC.len()] == ELF_MAGIC
        && std::fs::create_dir_all(root).is_ok()
    {
        let dst = cubin_path(root, &key);
        if !dst.is_file() {
            let pid = std::process::id();
            let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
            let tmp = root.join(format!(".tmp_{pid}_{seq}.cubin"));
            if std::fs::write(&tmp, &cubin).is_ok() && std::fs::rename(&tmp, &dst).is_err() {
                let _ = std::fs::remove_file(&tmp);
            }
        }
    }
    let arc: Arc<[u8]> = Arc::from(cubin);
    if let Ok(mut guard) = cubin_mem().lock() {
        guard.insert(key, Arc::clone(&arc));
    }
    arc
}

const fn bin_name() -> &'static str {
    if cfg!(windows) {
        "tileiras.exe"
    } else {
        "tileiras"
    }
}

/// Resolve the `tileiras` assembler binary following NVIDIA `cutile-ir`
/// precedence: `CUTILE_TILEIRAS_PATH`, then `CUDA_TOOLKIT_PATH/bin/tileiras`,
/// `CUDA_HOME/bin/tileiras`, `/usr/local/cuda/bin/tileiras` (when present),
/// and finally `"tileiras"` on `PATH`.
pub fn find_tileiras() -> PathBuf {
    if let Some(path) = std::env::var_os(ENV_TILEIRAS).filter(|v| !v.is_empty()) {
        return PathBuf::from(path);
    }
    let exe = bin_name();
    for var in [ENV_TOOLKIT, ENV_CUDAHOME] {
        if let Some(root) = std::env::var_os(var).filter(|v| !v.is_empty()) {
            return PathBuf::from(root).join("bin").join(exe);
        }
    }
    let default = Path::new(DEFAULT_BIN);
    if default.is_file() {
        return default.to_path_buf();
    }
    PathBuf::from(exe)
}

fn parse_ver(line: &str) -> Option<TileIrVersion> {
    let mut parts = line.trim().split('.');
    let maj: u32 = parts.next()?.trim().parse().ok()?;
    let min: u32 = parts.next()?.trim().parse().ok()?;
    if let Some(tag) = parts.next() {
        let _: u32 = tag.trim().parse().ok()?;
    }
    if parts.next().is_some() {
        return None;
    }
    match (maj, min) {
        (13, 2) => Some(TileIrVersion::V13_2),
        (13, 3) => Some(TileIrVersion::V13_3),
        (13, 4) => Some(TileIrVersion::V13_4),
        _ => None,
    }
}

/// Parse `tileiras --list-versions` stdout lines (`13.2`, `13.3`, `13.4`, with
/// optional `.tag` suffix) into a sorted, deduplicated version list.
pub fn parse_versions(text: &str) -> Vec<TileIrVersion> {
    let mut versions: Vec<TileIrVersion> = text.lines().filter_map(parse_ver).collect();
    versions.sort();
    versions.dedup();
    versions
}

fn probe_path(bin: &Path) -> Option<Vec<TileIrVersion>> {
    let output = Command::new(bin).arg("--list-versions").output().ok()?;
    if !output.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&output.stdout);
    let versions = parse_versions(&text);
    (!versions.is_empty()).then_some(versions)
}

/// Probe the installed `tileiras` assembler via `--list-versions`.
///
/// Returns `None` cleanly on hosts without `tileiras` (such as CUDA 13.0) or
/// when no supported Tile IR bytecode version (`13.2`–`13.4`) is advertised.
pub fn probe_tileiras() -> Option<Vec<TileIrVersion>> {
    probe_path(&find_tileiras())
}

/// Pick the newest version in `avail` compatible with compute capability
/// `(maj, min)` under `supports_tileir`.
pub fn pick_version(maj: u32, min: u32, avail: &[TileIrVersion]) -> Option<TileIrVersion> {
    avail
        .iter()
        .copied()
        .filter(|&ver| supports_tileir(maj, min, ver))
        .max()
}

struct TempFile(PathBuf);

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn unique_temp() -> PathBuf {
    let pid = std::process::id();
    let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    std::env::temp_dir().join(format!("baux_tileir_{pid}_{nanos}_{seq}"))
}

fn assemble_with(bin: &Path, bytecode: &[u8], sm: u32) -> CudaResult<Vec<u8>> {
    if bytecode.is_empty() {
        return Err("tileiras input bytecode is empty".into());
    }
    if sm < 80 {
        return Err(format!("tileiras requires sm_80 or newer, got sm_{sm}"));
    }
    let base = unique_temp();
    let tileir_file = TempFile(base.with_extension("tileir"));
    let cubin_file = TempFile(base.with_extension("cubin"));
    std::fs::write(&tileir_file.0, bytecode)
        .map_err(|e| format!("write {}: {e}", tileir_file.0.display()))?;
    let gpu = format!("sm_{sm}");
    let output = Command::new(bin)
        .arg("--gpu-name")
        .arg(&gpu)
        .arg("--opt-level=3")
        .arg("-o")
        .arg(&cubin_file.0)
        .arg(&tileir_file.0)
        .output()
        .map_err(|e| format!("failed to launch {}: {e}", bin.display()))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let detail = if stderr.trim().is_empty() {
            String::from_utf8_lossy(&output.stdout).trim().to_string()
        } else {
            stderr.trim().to_string()
        };
        return Err(format!(
            "{} --gpu-name {gpu} failed ({}): {detail}",
            bin.display(),
            output.status
        ));
    }
    let cubin = std::fs::read(&cubin_file.0)
        .map_err(|e| format!("read {}: {e}", cubin_file.0.display()))?;
    if cubin.is_empty() {
        return Err(format!(
            "{} produced an empty cubin for {gpu}",
            bin.display()
        ));
    }
    Ok(cubin)
}

/// Assemble pure binary `.tileir` bytecode into an ELF `.cubin` for `sm_{sm}`
/// using `tileiras`, checking the in-process and optional `TILEIR_CACHE_DIR`
/// content-addressed caches before invoking the assembler.
pub fn compile_cubin(bytecode: &[u8], sm: u32) -> CudaResult<Vec<u8>> {
    let bin = find_tileiras();
    let dir = cache_dir();
    let key = cubin_key(tool_tag(&bin), sm, bytecode);
    if let Some(hit) = read_cached(dir.as_deref(), &key) {
        return Ok(hit.to_vec());
    }
    let cubin = assemble_with(&bin, bytecode, sm)?;
    let arc = store_cached(dir.as_deref(), key, cubin);
    Ok(arc.to_vec())
}

fn assemble_batch(items: &[(u32, &[u8])]) -> (Vec<CudaResult<Arc<[u8]>>>, usize, usize) {
    if items.is_empty() {
        return (Vec::new(), 0, 0);
    }
    let bin = find_tileiras();
    let tag = tool_tag(&bin);
    let dir = cache_dir();
    let mut results: Vec<Option<CudaResult<Arc<[u8]>>>> = vec![None; items.len()];
    let mut miss_keys: Vec<(CubinKey, &[u8])> = Vec::new();
    let mut miss_map: HashMap<CubinKey, usize> = HashMap::new();
    let mut item_miss: Vec<Option<usize>> = vec![None; items.len()];
    let mut hits = 0usize;
    for (idx, &(sm, code)) in items.iter().enumerate() {
        let key = cubin_key(tag, sm, code);
        if let Some(hit) = read_cached(dir.as_deref(), &key) {
            results[idx] = Some(Ok(hit));
            hits += 1;
        } else if let Some(&mi) = miss_map.get(&key) {
            item_miss[idx] = Some(mi);
        } else {
            let mi = miss_keys.len();
            miss_map.insert(key, mi);
            miss_keys.push((key, code));
            item_miss[idx] = Some(mi);
        }
    }
    let misses = miss_keys.len();
    if misses > 0 {
        let workers = std::thread::available_parallelism()
            .map_or(4, |n| n.get())
            .min(MAX_WORKERS)
            .min(misses);
        let slots: Vec<Mutex<Option<CudaResult<Arc<[u8]>>>>> =
            (0..misses).map(|_| Mutex::new(None)).collect();
        let next = AtomicUsize::new(0);
        let run_worker = || loop {
            let i = next.fetch_add(1, Ordering::Relaxed);
            if i >= misses {
                break;
            }
            let (key, code) = miss_keys[i];
            let res = assemble_with(&bin, code, key.0)
                .map(|cubin| store_cached(dir.as_deref(), key, cubin));
            if let Ok(mut g) = slots[i].lock() {
                *g = Some(res);
            }
        };
        if workers <= 1 {
            run_worker();
        } else {
            std::thread::scope(|s| {
                for _ in 0..workers {
                    s.spawn(run_worker);
                }
            });
        }
        let assembled: Vec<CudaResult<Arc<[u8]>>> = slots
            .into_iter()
            .map(|m| {
                m.into_inner()
                    .ok()
                    .flatten()
                    .unwrap_or_else(|| Err(String::from("missing assembled cubin slot")))
            })
            .collect();
        for (idx, mi) in item_miss.into_iter().enumerate() {
            if let Some(mi) = mi {
                results[idx] = Some(assembled[mi].clone());
            }
        }
    }
    let out = results
        .into_iter()
        .map(|r| r.unwrap_or_else(|| Err(String::from("missing cubin result"))))
        .collect();
    (out, hits, misses)
}

pub(crate) fn device_sm(ctx: &CudaContext) -> CudaResult<(u32, u32, u32)> {
    let (maj_i, min_i) = ctx.compute_capability().map_err(cuda_error)?;
    let maj = u32::try_from(maj_i)
        .map_err(|_| format!("invalid CUDA compute capability major {maj_i}"))?;
    let min = u32::try_from(min_i)
        .map_err(|_| format!("invalid CUDA compute capability minor {min_i}"))?;
    Ok((maj, min, maj * 10 + min))
}

/// Audited CUDA driver `CUmodule` assembled from pure-Rust binary Tile IR.
pub struct TileModule {
    ctx: Arc<CudaContext>,
    module: sys::CUmodule,
    sm: u32,
}

impl TileModule {
    /// Load an ELF `.cubin` image into `ctx` via `cuModuleLoadData`.
    pub fn load_cubin(ctx: Arc<CudaContext>, cubin: &[u8], sm: u32) -> CudaResult<Self> {
        if cubin.len() < ELF_MAGIC.len() || cubin[..ELF_MAGIC.len()] != ELF_MAGIC {
            return Err(format!(
                "invalid cubin image ({} B): expected ELF magic header",
                cubin.len()
            ));
        }
        ctx.bind_to_thread().map_err(cuda_error)?;
        let mut module: sys::CUmodule = std::ptr::null_mut();
        // SAFETY: `ctx` is bound to the calling thread and `cubin` starts with
        // an ELF header describing its exact image bounds.
        unsafe { sys::cuModuleLoadData(&mut module, cubin.as_ptr().cast()) }
            .result()
            .map_err(cuda_error)?;
        Ok(Self { ctx, module, sm })
    }

    /// Lower `spec` directly to binary `.tileir`, assemble to `.cubin` via
    /// `tileiras`, and load into `ctx`.
    pub fn from_spec(
        ctx: Arc<CudaContext>,
        spec: &KernelSpec,
        ver: TileIrVersion,
    ) -> CudaResult<Self> {
        Self::from_aligned(ctx, spec, ver, 1)
    }

    /// Lower `spec` with static power-of-two dimension divisibility `dim_div`
    /// (`{1, 2, 4, 8, 16}`) to unlock Hopper/Blackwell TMA + WGMMA paths.
    pub fn from_aligned(
        ctx: Arc<CudaContext>,
        spec: &KernelSpec,
        ver: TileIrVersion,
        dim_div: u64,
    ) -> CudaResult<Self> {
        let (maj, min, sm) = device_sm(&ctx)?;
        if !supports_tileir(maj, min, ver) {
            return Err(format!(
                "{}: sm_{sm} does not support CUDA Tile IR {}",
                spec.name,
                ver.tag()
            ));
        }
        let bytecode = tileir::emit_aligned(spec, sm, ver, dim_div)?;
        let cubin = compile_cubin(&bytecode, sm)?;
        Self::load_cubin(ctx, &cubin, sm)
    }

    /// Lower every kernel in `prog` to binary `.tileir`, assemble via
    /// `tileiras`, and load into `ctx`.
    pub fn from_prog(
        ctx: Arc<CudaContext>,
        prog: &Program,
        ver: TileIrVersion,
    ) -> CudaResult<Self> {
        let (maj, min, sm) = device_sm(&ctx)?;
        if !supports_tileir(maj, min, ver) {
            return Err(format!(
                "{}: sm_{sm} does not support CUDA Tile IR {}",
                prog.name,
                ver.tag()
            ));
        }
        let bytecode = tileir::emit_binprog(prog, sm, ver)?;
        let cubin = compile_cubin(&bytecode, sm)?;
        Self::load_cubin(ctx, &cubin, sm)
    }

    /// Target architecture code (`10 * major + minor`, e.g., `80`, `90`,
    /// `100`).
    pub const fn sm(&self) -> u32 {
        self.sm
    }

    /// Borrow the owning CUDA context.
    pub fn context(&self) -> &Arc<CudaContext> {
        &self.ctx
    }

    /// Return the underlying CUDA driver module handle.
    pub const fn raw_module(&self) -> sys::CUmodule {
        self.module
    }

    /// Resolve a kernel entry symbol to its raw `CUfunction`.
    pub fn get_func(&self, name: &str) -> CudaResult<sys::CUfunction> {
        self.ctx.bind_to_thread().map_err(cuda_error)?;
        let c_name = CString::new(name).map_err(|e| e.to_string())?;
        let mut func: sys::CUfunction = std::ptr::null_mut();
        // SAFETY: `self.ctx` is bound, `self.module` is live, and `c_name` is
        // NUL-terminated.
        unsafe { sys::cuModuleGetFunction(&mut func, self.module, c_name.as_ptr()) }
            .result()
            .map_err(cuda_error)?;
        Ok(func)
    }

    /// Resolve kernel `name` and query CUDA driver function attributes
    /// `(func, regs, smem, local)` without rejecting non-zero local spills.
    pub fn func_stats(&self, name: &str) -> CudaResult<(sys::CUfunction, u32, u32, u32)> {
        let func = self.get_func(name)?;
        let mut local_b = 0i32;
        let mut regs = 0i32;
        let mut smem = 0i32;
        // SAFETY: `self.ctx` was bound by `get_func`, `func` belongs to the
        // live `self.module`, and all output pointers are valid stack locals.
        unsafe {
            sys::cuFuncGetAttribute(
                &mut local_b,
                sys::CUfunction_attribute_enum_CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES,
                func,
            )
            .result()
            .map_err(cuda_error)?;
            sys::cuFuncGetAttribute(
                &mut regs,
                sys::CUfunction_attribute_enum_CU_FUNC_ATTRIBUTE_NUM_REGS,
                func,
            )
            .result()
            .map_err(cuda_error)?;
            sys::cuFuncGetAttribute(
                &mut smem,
                sys::CUfunction_attribute_enum_CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES,
                func,
            )
            .result()
            .map_err(cuda_error)?;
        }
        let regs_u =
            u32::try_from(regs).map_err(|_| format!("invalid num_regs {regs} for {name}"))?;
        let smem_u = u32::try_from(smem)
            .map_err(|_| format!("invalid shared_size_bytes {smem} for {name}"))?;
        let local_u = u32::try_from(local_b)
            .map_err(|_| format!("invalid local_size_bytes {local_b} for {name}"))?;
        Ok((func, regs_u, smem_u, local_u))
    }

    /// Audit kernel `name` via CUDA driver function attributes, enforcing the
    /// `0 B` local-memory spill gate and returning `(regs, smem, local)`.
    pub fn audit_func(&self, name: &str) -> CudaResult<(u32, u32, u32)> {
        let (_, regs, smem, local) = self.func_stats(name)?;
        if local > 0 {
            return Err(format!(
                "tileir kernel {name} spilled {local} B local memory (regs={regs}, smem={smem} B)"
            ));
        }
        Ok((regs, smem, local))
    }

    /// Launch a resolved Tile IR `CUfunction` on `stream` with parameter order
    /// `(ptrs: u64, dims: i32, scalars: f32)` and Tile IR fixed launch shape
    /// `block_dim = (1, 1, 1)`, `shared_mem = 0`.
    pub fn launch_func(
        &self,
        func: sys::CUfunction,
        stream: &CudaStream,
        spec: &KernelSpec,
        env: &[(&str, u32)],
        scalars: &[f32],
        ptrs: &[u64],
    ) -> CudaResult<()> {
        if !Arc::ptr_eq(&self.ctx, stream.context()) {
            return Err(format!(
                "{}: TileModule and CudaStream belong to different contexts",
                spec.name
            ));
        }
        if ptrs.len() != spec.bufs.len() {
            return Err(format!(
                "{}: expected {} buffer ptrs, got {}",
                spec.name,
                spec.bufs.len(),
                ptrs.len()
            ));
        }
        if scalars.len() != spec.scalars.len() {
            return Err(format!(
                "{}: expected {} scalars, got {}",
                spec.name,
                spec.scalars.len(),
                scalars.len()
            ));
        }
        let mut dims: Vec<i32> = Vec::with_capacity(spec.dims.len());
        for &name in &spec.dims {
            let val = Dim::Sym(name).resolve(env)?;
            let val_i = i32::try_from(val)
                .map_err(|_| format!("{}: dim '{name}' ({val}) exceeds i32::MAX", spec.name))?;
            dims.push(val_i);
        }
        for b in &spec.bufs {
            let elems = b.shape.elems_in(&spec.dims, env)?;
            if elems > i32::MAX as usize {
                return Err(format!(
                    "{}: buf '{}' elems ({elems}) exceeds TileIR i32::MAX",
                    spec.name, b.name
                ));
            }
        }
        let (gx, gy, gz) = tileir::tile_grid(spec, env)?;
        let mut dev_ptrs: Vec<u64> = ptrs.to_vec();
        let mut scalar_words: Vec<u32> = spec
            .scalars
            .iter()
            .zip(scalars)
            .map(|(p, v)| match p.dtype {
                DType::U32 => *v as u32,
                DType::I32 => (*v as i32) as u32,
                _ => v.to_bits(),
            })
            .collect();
        let mut params: Vec<*mut c_void> =
            Vec::with_capacity(dev_ptrs.len() + dims.len() + scalar_words.len());
        for ptr in &mut dev_ptrs {
            params.push(std::ptr::from_mut(ptr).cast::<c_void>());
        }
        for d in &mut dims {
            params.push(std::ptr::from_mut(d).cast::<c_void>());
        }
        for s in &mut scalar_words {
            params.push(std::ptr::from_mut(s).cast::<c_void>());
        }
        self.ctx.bind_to_thread().map_err(cuda_error)?;
        // SAFETY: `self.ctx` is bound, `func` belongs to `self.module`,
        // `dev_ptrs`, `dims`, and `scalar_vals` outlive `cuLaunchKernel`, and
        // `tileiras` `.cubin` entries launch with `block_dim = (1, 1, 1)` and
        // `shared_mem = 0`.
        unsafe {
            sys::cuLaunchKernel(
                func,
                gx,
                gy,
                gz,
                1,
                1,
                1,
                0,
                stream.cu_stream(),
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        }
        .result()
        .map_err(cuda_error)
    }

    /// Resolve `spec.name` and launch it on `stream` via [`Self::launch_func`].
    pub fn launch(
        &self,
        stream: &CudaStream,
        spec: &KernelSpec,
        env: &[(&str, u32)],
        scalars: &[f32],
        ptrs: &[u64],
    ) -> CudaResult<()> {
        let func = self.get_func(spec.name)?;
        self.launch_func(func, stream, spec, env, scalars, ptrs)
    }
}

impl Drop for TileModule {
    fn drop(&mut self) {
        if !self.module.is_null() {
            let _ = self.ctx.bind_to_thread();
            // SAFETY: `self.module` was loaded via `cuModuleLoadData` on
            // `self.ctx` and is unloaded exactly once on drop.
            unsafe {
                let _ = sys::cuModuleUnload(self.module);
            }
            self.module = std::ptr::null_mut();
        }
    }
}

fn lane_layout(plan: &ArenaPlan) -> (u64, u64, u64) {
    let align = plan.align.max(ARENA_ALIGN);
    let copy_base = if plan.copy_peak == 0 {
        plan.compute_peak
    } else {
        plan.compute_peak.next_multiple_of(align)
    };
    let after_copy = copy_base.saturating_add(plan.copy_peak);
    let coll_base = if plan.collective_peak == 0 {
        after_copy
    } else {
        after_copy.next_multiple_of(align)
    };
    let total = coll_base
        .saturating_add(plan.collective_peak)
        .max(plan.total_peak())
        .max(ARENA_ALIGN);
    (copy_base, coll_base, total)
}

fn plan_offset(
    plan: &ArenaPlan,
    copy_base: u64,
    coll_base: u64,
    total: u64,
    id: u32,
) -> Option<(u64, u64)> {
    let slot = plan.slot_of(id)?;
    let off = match slot.lane {
        ArenaLane::Compute => slot.offset,
        ArenaLane::Copy => copy_base.checked_add(slot.offset)?,
        ArenaLane::Collective => coll_base.checked_add(slot.offset)?,
    };
    let end = off.checked_add(slot.bytes)?;
    (end <= total).then_some((off, slot.bytes))
}

/// Single-allocation FBIP NVIDIA CUDA scratch arena mirroring `MetalArena`.
///
/// Allocates ONE contiguous zeroed `DeviceBuffer<u8>` partitioned across
/// `Compute`, `Copy`, and `Collective` lanes planned by
/// [`ArenaPlan::solve_tlsf`].
pub struct CudaArena {
    plan: ArenaPlan,
    buf: DeviceBuffer<u8>,
    copy_base: u64,
    coll_base: u64,
}

impl CudaArena {
    /// Allocate ONE zero-initialized device buffer covering `plan`
    /// (`>= ARENA_ALIGN` bytes) with compute, copy, and collective lanes
    /// isolated at `>= ARENA_ALIGN` boundaries.
    pub fn allocate(stream: &CudaStream, plan: ArenaPlan) -> CudaResult<Self> {
        let (copy_base, coll_base, bytes) = lane_layout(&plan);
        let len = usize::try_from(bytes)
            .map_err(|_| format!("CUDA arena size {bytes} B exceeds host usize"))?;
        let buf = DeviceBuffer::<u8>::zeroed(stream, len).map_err(cuda_error)?;
        Ok(Self {
            plan,
            buf,
            copy_base,
            coll_base,
        })
    }

    /// Borrow the static [`ArenaPlan`] backing this arena.
    pub const fn plan(&self) -> &ArenaPlan {
        &self.plan
    }

    /// Borrow the single underlying device buffer.
    pub const fn buffer(&self) -> &DeviceBuffer<u8> {
        &self.buf
    }

    /// Return `(byte_offset, byte_len)` for arena slot `id` across `Compute`,
    /// `Copy` (`copy_base + offset`), and `Collective` (`coll_base + offset`).
    pub fn slot_offset(&self, id: u32) -> Option<(u64, u64)> {
        plan_offset(
            &self.plan,
            self.copy_base,
            self.coll_base,
            self.total_bytes(),
            id,
        )
    }

    /// Return the raw device pointer `base_ptr + byte_offset` for slot `id`.
    pub fn slot_ptr(&self, id: u32) -> Option<u64> {
        let (off, _) = self.slot_offset(id)?;
        let base: u64 = self.buf.cu_deviceptr();
        base.checked_add(off)
    }

    /// Total allocated device byte capacity of the arena buffer.
    pub fn total_bytes(&self) -> u64 {
        self.buf.num_bytes() as u64
    }
}

/// Compiled CUDA TileIR kernel paired with its canonical [`KernelSpec`] and
/// pre-resolved `CUfunction` handle (required for zero-overhead `CudaGraph`
/// capture). Unused specs in a plan leave `module` and `func` as `None`.
pub struct CudaKernel {
    pub spec: KernelSpec,
    pub module: Option<TileModule>,
    func: Option<sys::CUfunction>,
}

enum CudaStep {
    Kernel { spec_idx: usize, ptrs: Vec<u64> },
    Repeat { body: Vec<CudaStep> },
}

/// Pre-resolved immutable CUDA device pointers and optional captured
/// [`CudaGraph`] for zero-allocation single-launch [`State::run`] replay.
pub struct CudaExec {
    graph: Option<CudaGraph>,
    steps: Vec<CudaStep>,
}

/// NVIDIA CUDA TileIR compilation and single-arena FBIP execution [`Target`].
pub struct Cuda {
    ctx: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    ver: TileIrVersion,
    use_graph: bool,
}

impl Cuda {
    /// Construct a CUDA TileIR target from an existing context, stream, and
    /// negotiated Tile IR version (CUDA graph capture enabled by default).
    pub fn new(ctx: Arc<CudaContext>, stream: Arc<CudaStream>, ver: TileIrVersion) -> Self {
        Self {
            ctx,
            stream,
            ver,
            use_graph: true,
        }
    }

    /// Toggle automatic [`CudaGraph`] capture during `prepare_plan`.
    pub const fn with_graph(mut self, enabled: bool) -> Self {
        self.use_graph = enabled;
        self
    }

    /// Borrow the underlying CUDA stream.
    pub fn stream(&self) -> &Arc<CudaStream> {
        &self.stream
    }

    fn resolve_bound(
        bound: Vec<BoundStep>,
        base_p: u64,
        arena: &CudaArena,
    ) -> CudaResult<Vec<CudaStep>> {
        let mut out = Vec::with_capacity(bound.len());
        for bs in bound {
            match bs {
                BoundStep::Kernel { spec_idx, refs } => {
                    let mut row = Vec::with_capacity(refs.len());
                    for store in refs {
                        match store {
                            StorageRef::Persistent { offset, .. } => {
                                let ptr = base_p.checked_add(offset).ok_or_else(|| {
                                    String::from("CUDA persistent pointer overflow")
                                })?;
                                row.push(ptr);
                            }
                            StorageRef::Scratch { slot, .. } => {
                                let ptr = arena
                                    .slot_ptr(slot)
                                    .ok_or_else(|| format!("CUDA arena slot {slot} missing"))?;
                                row.push(ptr);
                            }
                        }
                    }
                    out.push(CudaStep::Kernel {
                        spec_idx,
                        ptrs: row,
                    });
                }
                BoundStep::Repeat { body, .. } => {
                    out.push(CudaStep::Repeat {
                        body: Self::resolve_bound(body, base_p, arena)?,
                    });
                }
            }
        }
        Ok(out)
    }

    fn resolve_exec(
        &self,
        plan: &CompiledPlan,
        pmap: &PersistentMap,
        arena: &CudaArena,
        persistent: &DeviceBuffer<u8>,
        kernels: &[CudaKernel],
    ) -> CudaResult<Vec<CudaStep>> {
        let specs: Vec<&KernelSpec> = kernels.iter().map(|k| &k.spec).collect();
        let bound = resolve_plan(plan, pmap, &specs)?;
        let base_p: u64 = persistent.cu_deviceptr();
        Self::resolve_bound(bound, base_p, arena)
    }

    fn spec_masks(
        steps: &[baux_opt::semantics::plan::PlanStep],
        specs: &[(KernelSpec, TileSchedule)],
        masks: &mut [u32],
        used: &mut [bool],
    ) {
        use baux_opt::semantics::ir::{Pattern, Shape};
        for step in steps {
            match &step.op {
                PlanOp::Kernel { spec_idx, dims, .. } => {
                    if *spec_idx >= specs.len() {
                        continue;
                    }
                    let spec = &specs[*spec_idx].0;
                    used[*spec_idx] = true;
                    for b in &spec.bufs {
                        if let Shape::Mat(_, cols) | Shape::BatchedMat(_, _, cols) = b.shape {
                            match cols.resolve_in(&spec.dims, dims) {
                                Ok(v) if v > 0 => masks[*spec_idx] |= v,
                                _ => masks[*spec_idx] |= 1,
                            }
                        }
                    }
                    if let Pattern::Gemm { m, n, k, .. } = &spec.pattern {
                        for d in [*m, *n, *k] {
                            match d.resolve_in(&spec.dims, dims) {
                                Ok(v) if v > 0 => masks[*spec_idx] |= v,
                                _ => masks[*spec_idx] |= 1,
                            }
                        }
                    }
                }
                PlanOp::Repeat { body, .. } => Self::spec_masks(body, specs, masks, used),
                _ => {}
            }
        }
    }

    fn enqueue_slice(
        &self,
        steps: &[baux_opt::semantics::plan::PlanStep],
        kernels: &[CudaKernel],
        exec: &[CudaStep],
    ) -> CudaResult<()> {
        for (step, cs) in steps.iter().zip(exec.iter()) {
            match (&step.op, cs) {
                (PlanOp::Kernel { dims, scalars, .. }, CudaStep::Kernel { spec_idx, ptrs }) => {
                    let kernel = &kernels[*spec_idx];
                    let (Some(module), Some(func)) = (&kernel.module, kernel.func) else {
                        return Err(format!(
                            "CUDA kernel '{}' (spec_idx={spec_idx}) was not compiled",
                            kernel.spec.name
                        ));
                    };
                    module.launch_func(func, &self.stream, &kernel.spec, dims, scalars, ptrs)?;
                }
                (PlanOp::Repeat { trips, body, .. }, CudaStep::Repeat { body: cbody }) => {
                    for _ in 0..*trips {
                        self.enqueue_slice(body, kernels, cbody)?;
                    }
                }
                _ => return Err(format!("Cuda target does not support op {:?}", step.op)),
            }
        }
        Ok(())
    }

    fn enqueue_prefix(
        &self,
        plan: &CompiledPlan,
        kernels: &[CudaKernel],
        exec: &[CudaStep],
        steps: usize,
    ) -> CudaResult<()> {
        if steps > plan.steps.len() || steps > exec.len() {
            return Err(format!(
                "Cuda enqueue_prefix steps {steps} exceeds plan len {}",
                plan.steps.len()
            ));
        }
        self.enqueue_slice(&plan.steps[..steps], kernels, &exec[..steps])
    }

    fn enqueue_steps(
        &self,
        plan: &CompiledPlan,
        kernels: &[CudaKernel],
        exec: &[CudaStep],
    ) -> CudaResult<()> {
        self.enqueue_prefix(plan, kernels, exec, plan.steps.len())
    }
}

impl Target for Cuda {
    type Arena = CudaArena;
    type Persistent = DeviceBuffer<u8>;
    type Kernel = CudaKernel;
    type Prepared = CudaExec;
    type Err = String;

    fn allocate_arena(&self, plan: &ArenaPlan) -> Result<Self::Arena, Self::Err> {
        CudaArena::allocate(&self.stream, plan.clone())
    }

    fn allocate_persistent(&self, bytes: u64) -> Result<Self::Persistent, Self::Err> {
        let len = usize::try_from(bytes.max(ARENA_ALIGN))
            .map_err(|_| format!("CUDA persistent size {bytes} B exceeds host usize"))?;
        DeviceBuffer::<u8>::zeroed(&self.stream, len).map_err(cuda_error)
    }

    fn compile_kernel(
        &self,
        spec: &KernelSpec,
        sched: TileSchedule,
    ) -> Result<Self::Kernel, Self::Err> {
        use baux_opt::semantics::ir::Pattern;
        let mut cands = vec![sched];
        if matches!(spec.pattern, Pattern::Gemm { .. }) {
            let wgmma = TileSchedule {
                bm: 64,
                bn: 128,
                bk: 32,
                swizzle_log: 1,
                load_latency: 2,
                ..sched
            };
            if wgmma != sched {
                cands.push(wgmma);
            }
            let base = TileSchedule::default();
            if base != sched {
                cands.push(base);
            }
        } else if matches!(
            spec.pattern,
            Pattern::SparseAttnPull { .. } | Pattern::FlashAttn { .. }
        ) {
            let base = TileSchedule::default();
            if base != sched {
                cands.push(base);
            }
        }
        let mut last_err = String::new();
        for cand in cands {
            let mut tuned = spec.clone();
            tuned.schedule = cand;
            let module = TileModule::from_spec(Arc::clone(&self.ctx), &tuned, self.ver)?;
            match module.audit_func(tuned.name) {
                Ok(_) => {
                    let func = module.get_func(tuned.name)?;
                    return Ok(CudaKernel {
                        spec: tuned,
                        module: Some(module),
                        func: Some(func),
                    });
                }
                Err(e) => last_err = e,
            }
        }
        Err(last_err)
    }

    fn compile_kernels(
        &self,
        plan: &CompiledPlan,
        specs: &[(KernelSpec, TileSchedule)],
    ) -> Result<Vec<Self::Kernel>, Self::Err> {
        use baux_opt::semantics::ir::Pattern;
        let (maj, min, sm) = device_sm(&self.ctx)?;
        if !supports_tileir(maj, min, self.ver) {
            return Err(format!(
                "sm_{sm} does not support CUDA Tile IR {}",
                self.ver.tag()
            ));
        }
        let mut masks = vec![0u32; specs.len()];
        let mut used = vec![false; specs.len()];
        Self::spec_masks(&plan.steps, specs, &mut masks, &mut used);

        let mut active: Vec<(usize, KernelSpec, Vec<u8>)> = Vec::new();
        for (si, (spec, sched)) in specs.iter().enumerate() {
            if !used[si] {
                continue;
            }
            let mut ks = spec.clone();
            ks.schedule = *sched;
            let div = if masks[si] != 0
                && matches!(
                    ks.pattern,
                    Pattern::Gemm { .. }
                        | Pattern::FlashAttn { .. }
                        | Pattern::SparseAttnPull { .. }
                        | Pattern::RaggedGemm { .. }
                        | Pattern::Map { .. }
                ) {
                1u64 << masks[si].trailing_zeros().min(4)
            } else {
                1
            };
            let code = if div >= 2 {
                tileir::emit_aligned(&ks, sm, self.ver, div)
                    .or_else(|_| tileir::emit_bytecode(&ks, sm, self.ver))?
            } else {
                tileir::emit_bytecode(&ks, sm, self.ver)?
            };
            active.push((si, ks, code));
        }

        let batch: Vec<(u32, &[u8])> = active.iter().map(|(_, _, c)| (sm, c.as_slice())).collect();
        let (cubins, _, _) = assemble_batch(&batch);
        let mut out: Vec<CudaKernel> = specs
            .iter()
            .map(|(spec, _)| CudaKernel {
                spec: spec.clone(),
                module: None,
                func: None,
            })
            .collect();
        for ((si, ks, _), res) in active.into_iter().zip(cubins) {
            let loaded = res
                .and_then(|cubin| TileModule::load_cubin(Arc::clone(&self.ctx), &cubin, sm))
                .and_then(|module| {
                    let (func, _, _, local) = module.func_stats(ks.name)?;
                    if local == 0 {
                        Ok(CudaKernel {
                            spec: ks,
                            module: Some(module),
                            func: Some(func),
                        })
                    } else {
                        Err(format!("{} spilled {local} B", ks.name))
                    }
                });
            out[si] = match loaded {
                Ok(kernel) => kernel,
                Err(_) => {
                    let (spec, sched) = &specs[si];
                    self.compile_kernel(spec, *sched)?
                }
            };
        }
        Ok(out)
    }

    fn prepare_plan(
        &self,
        plan: &CompiledPlan,
        pmap: &PersistentMap,
        arena: &Self::Arena,
        persistent: &Self::Persistent,
        kernels: &[Self::Kernel],
    ) -> Result<Self::Prepared, Self::Err> {
        let steps = self.resolve_exec(plan, pmap, arena, persistent, kernels)?;
        let graph = if self.use_graph && !steps.is_empty() && !self.stream.cu_stream().is_null() {
            Some(CudaGraph::capture(
                Arc::clone(&self.ctx),
                Arc::clone(&self.stream),
                || self.enqueue_steps(plan, kernels, &steps),
            )?)
        } else {
            None
        };
        Ok(CudaExec { steps, graph })
    }

    fn run_plan(
        &self,
        plan: &CompiledPlan,
        _arena: &mut Self::Arena,
        _persistent: &mut Self::Persistent,
        kernels: &[Self::Kernel],
        prep: &mut Self::Prepared,
    ) -> Result<(), Self::Err> {
        if let Some(ref graph) = prep.graph {
            graph.launch()?;
        } else {
            self.enqueue_steps(plan, kernels, &prep.steps)?;
        }
        self.stream.synchronize().map_err(cuda_error)
    }

    fn run_prefix(
        &self,
        plan: &CompiledPlan,
        _arena: &mut Self::Arena,
        _persistent: &mut Self::Persistent,
        kernels: &[Self::Kernel],
        prep: &mut Self::Prepared,
        steps: usize,
    ) -> Result<(), Self::Err> {
        self.enqueue_prefix(plan, kernels, &prep.steps, steps)?;
        self.stream.synchronize().map_err(cuda_error)
    }

    fn execute(
        &self,
        plan: &CompiledPlan,
        pmap: &PersistentMap,
        arena: &mut Self::Arena,
        persistent: &mut Self::Persistent,
        kernels: &[Self::Kernel],
    ) -> Result<(), Self::Err> {
        let steps = self.resolve_exec(plan, pmap, arena, persistent, kernels)?;
        self.enqueue_steps(plan, kernels, &steps)?;
        self.stream.synchronize().map_err(cuda_error)
    }

    fn read_persistent(
        &self,
        persistent: &Self::Persistent,
        offset: u64,
        dst: &mut [u8],
    ) -> Result<(), Self::Err> {
        if dst.is_empty() {
            return Ok(());
        }
        let len = dst.len() as u64;
        let end = offset
            .checked_add(len)
            .ok_or_else(|| String::from("CUDA persistent read overflow"))?;
        let cap = persistent.num_bytes() as u64;
        if end > cap {
            return Err(format!(
                "CUDA persistent read {offset}..{end} exceeds capacity {cap}"
            ));
        }
        let src_ptr = persistent
            .cu_deviceptr()
            .checked_add(offset)
            .ok_or_else(|| String::from("CUDA persistent pointer overflow"))?;
        self.ctx.bind_to_thread().map_err(cuda_error)?;
        // SAFETY: `offset..end` lies strictly inside `persistent`, `dst` is
        // valid writable host memory of `dst.len()` bytes, and `synchronize()`
        // finishes before returning.
        let enqueued = unsafe {
            cuda_core::simt::memory::memcpy_dtoh_async(
                dst.as_mut_ptr(),
                src_ptr,
                dst.len(),
                self.stream.cu_stream(),
            )
            .map_err(cuda_error)
        };
        let synced = self.stream.synchronize().map_err(cuda_error);
        enqueued?;
        synced
    }

    fn write_persistent(
        &self,
        persistent: &mut Self::Persistent,
        offset: u64,
        src: &[u8],
    ) -> Result<(), Self::Err> {
        if src.is_empty() {
            return Ok(());
        }
        let len = src.len() as u64;
        let end = offset
            .checked_add(len)
            .ok_or_else(|| String::from("CUDA persistent write overflow"))?;
        let cap = persistent.num_bytes() as u64;
        if end > cap {
            return Err(format!(
                "CUDA persistent write {offset}..{end} exceeds capacity {cap}"
            ));
        }
        let dst_ptr = persistent
            .cu_deviceptr()
            .checked_add(offset)
            .ok_or_else(|| String::from("CUDA persistent pointer overflow"))?;
        self.ctx.bind_to_thread().map_err(cuda_error)?;
        // SAFETY: `offset..end` lies strictly inside `persistent`, `src` stays
        // alive and immutable until `synchronize()` completes.
        let enqueued = unsafe {
            cuda_core::simt::memory::memcpy_htod_async(
                dst_ptr,
                src.as_ptr(),
                src.len(),
                self.stream.cu_stream(),
            )
            .map_err(cuda_error)
        };
        let synced = self.stream.synchronize().map_err(cuda_error);
        enqueued?;
        synced
    }
}

fn swz_bgemm(def: TileSchedule) -> KernelSpec {
    let mut spec = ops::bgemm(
        false,
        false,
        false,
        TileSchedule {
            swizzle_log: 2,
            ..def
        },
    );
    spec.name = "bgemm_nn_swz";
    spec
}

fn f16_bgemm(def: TileSchedule) -> KernelSpec {
    let mut spec = ops::bgemm(false, false, false, def);
    spec.name = "bgemm_nn_f16";
    for b in &mut spec.bufs {
        b.dtype = DType::F16;
    }
    spec
}

fn audit_specs() -> Vec<KernelSpec> {
    let def = TileSchedule::default();
    let mut specs = vec![
        ops::axpby(),
        ops::polya_step(),
        ops::polya_gamma(),
        ops::polya_prec(),
        ops::gaussian_nll(),
        ops::pinball_loss(),
        ops::huber_loss(),
        ops::lse_max(),
        ops::lse_row(),
        ops::rms_norm(),
        ops::rms_tangent(),
        ops::axis_stats(),
        ops::lbl_accum(),
        ops::quantile_solve(),
        ops::quantile_pull(),
        ops::spd_tiny(def),
        ops::bgemm(false, false, false, def),
        ops::bgemm(false, true, false, def),
        ops::bgemm(true, false, false, def),
        ops::bgemm(true, true, false, def),
        ops::bgemm(true, false, true, def),
        ops::bgemm_half(false, false, false, def),
        ops::bgemm_half(false, true, false, def),
        ops::bgemm_half(true, false, false, def),
        ops::bgemm_bf16(false, false, false, def),
        ops::bgemm_bf16(false, true, false, def),
        ops::bgemm_bf16(true, false, false, def),
        ops::cast_f16(),
        ops::cast_bf16(),
        ops::ftu_tau(),
        swz_bgemm(def),
        f16_bgemm(def),
        ops::gemm_epilogue(def),
        ops::flash_attn(false, def),
        ops::flash_attn(true, def),
        ops::ragged_gemm(false, false, def),
        ops::sparse_attn(true, def),
        ops::sparse_lse(true, def),
        ops::sparse_pull(true, def),
        ops::sparse_bwd(true, def),
        ops::sparse_hbwd(true, def),
        ops::gqa_sum(),
    ];
    specs.extend(belief::canonical_belief());
    specs.extend(krig::canonical_krig());
    specs.extend(canonical_train());
    specs.extend(mhc_specs());
    specs
}

fn mhc_specs() -> Vec<KernelSpec> {
    let mut model = ModelConfig::slowrun_4k();
    model.layers = 2;
    model.d_model = 64;
    model.q_heads = 4;
    model.kv_heads = 2;
    model.head_dim = 16;
    model.ffn_width = 64;
    model.experts = 4;
    model.top_k = 2;
    model.context = 64;
    model.chunk_rows = 64;
    model.head = HeadKind::GumbelSoftmax { vocab: 128, k: 8 };
    let mut out = Vec::new();
    let mut seen: std::collections::HashSet<(&'static str, String)> =
        std::collections::HashSet::new();
    for mode in [
        OptMode::Polar,
        OptMode::NewtonPolar,
        OptMode::KronPolar,
        OptMode::RmtPolar,
    ] {
        let cfg = MhcCfg {
            mode,
            gemm_dtype: Some(DType::Bf16),
            ..MhcCfg::default()
        };
        if let Ok(mp) = lower_mhc(&model, cfg, TileSchedule::default()) {
            for (spec, _) in mp.specs {
                if seen.insert((spec.name, format!("{:?}", spec.bufs))) {
                    out.push(spec);
                }
            }
        }
    }
    out
}

/// Profiles one warmed step of the `263.2M` `FBT mHC4 + PISA` model (`5L x
/// 512`, `64` experts, `262,144` vocab, `4,096` context, `bf16`, `rmt-polar`),
/// separating host `bind_batch` time from per-kernel synchronized GPU times.
pub fn mhc_profile(_args: &[String]) -> CudaResult<()> {
    use baux::semantics::bayes_op::lower::{MhcCfg, lower_mhc};
    use baux::semantics::bayes_op::model::{HeadKind, ModelConfig, YarnConfig};
    let model = ModelConfig {
        d_model: 512,
        layers: 5,
        kv_anchors: 3,
        q_heads: 8,
        kv_heads: 1,
        head_dim: 64,
        ffn_width: 256,
        experts: 64,
        top_k: 3,
        context: 4096,
        chunk_rows: 4096,
        yarn: YarnConfig::for_context(4096, 4096, 10_000.0),
        head: HeadKind::GumbelSoftmax {
            vocab: 262_144,
            k: 8,
        },
    };
    let cfg = MhcCfg {
        mode: OptMode::RmtPolar,
        gemm_dtype: Some(DType::Bf16),
        ..MhcCfg::default()
    };
    let sched = TileSchedule {
        bm: 128,
        bn: 128,
        bk: 64,
        swizzle_log: 2,
        load_latency: 4,
        ..TileSchedule::default()
    };
    let mp = lower_mhc(&model, cfg, sched)?;
    let ctx = CudaContext::new(0).map_err(cuda_error)?;
    let (maj, min, sm) = device_sm(&ctx)?;
    let avail = probe_tileiras().ok_or("tileiras not found")?;
    let ver = pick_version(maj, min, &avail)
        .ok_or_else(|| format!("no compatible Tile IR version for sm_{sm}"))?;
    let stream = ctx.new_stream().map_err(cuda_error)?;
    let target = Cuda::new(ctx, stream, ver);
    let mut st = State::new(target, mp.plan.clone(), &mp.specs, Vec::new())?;
    mp.init_mhc(&mut st, 42, 0.0025, 0.0005)?;
    let toks: Vec<u32> = (0..4096u32).map(|i| (i * 17 + 3) % 262_144).collect();
    let lbls: Vec<u32> = (0..4096u32).map(|i| (i * 17 + 4) % 262_144).collect();
    // Warm up 2 full steps (captures CUDA graph / warms allocator).
    for s in 0..2u64 {
        let (ns, _) = mp.step_mhc(st, &toks, &lbls, 100 + s)?;
        st = ns;
    }
    let t_full = Instant::now();
    let (ns, loss) = mp.step_mhc(st, &toks, &lbls, 102)?;
    let full_ms = t_full.elapsed().as_secs_f64() * 1000.0;
    st = ns;

    let t_gpu = Instant::now();
    st = st.run()?;
    let gpu_only_ms = t_gpu.elapsed().as_secs_f64() * 1000.0;
    let host_bind_ms = (full_ms - gpu_only_ms).max(0.0);

    let resolved = st.target().resolve_exec(
        st.plan(),
        st.persistent_map(),
        st.arena(),
        st.persistent(),
        st.kernels(),
    )?;
    let mut by_name: std::collections::BTreeMap<&'static str, (usize, f64)> =
        std::collections::BTreeMap::new();
    let mut total_ms = 0.0f64;
    let mut fwd_ms = 0.0f64;
    for (idx, (step, cstep)) in st.plan().steps.iter().zip(&resolved).enumerate() {
        let (
            PlanOp::Kernel {
                name,
                dims,
                scalars,
                ..
            },
            CudaStep::Kernel {
                spec_idx: si,
                ptrs: row,
            },
        ) = (&step.op, cstep)
        else {
            continue;
        };
        let kernel = &st.kernels()[*si];
        let (Some(module), Some(func)) = (&kernel.module, kernel.func) else {
            continue;
        };
        let ts = Instant::now();
        module.launch_func(func, st.target().stream(), &kernel.spec, dims, scalars, row)?;
        st.target().stream().synchronize().map_err(cuda_error)?;
        let dt = ts.elapsed().as_secs_f64() * 1000.0;
        total_ms += dt;
        if idx < mp.eval_steps {
            fwd_ms += dt;
        }
        let entry = by_name.entry(*name).or_insert((0, 0.0));
        entry.0 += 1;
        entry.1 += dt;
    }
    let mut rows_p: Vec<(&'static str, usize, f64)> =
        by_name.into_iter().map(|(k, (c, ms))| (k, c, ms)).collect();
    rows_p.sort_by(|a, b| b.2.total_cmp(&a.2));
    println!(
        "mhc-profile: full_ms={full_ms:.2} gpu_run_ms={gpu_only_ms:.2} host_bind_ms={host_bind_ms:.2} loss={loss:.4}"
    );
    println!(
        "mhc-profile: sync_gpu_ms={total_ms:.2} fwd_ms={fwd_ms:.2} ({:.1}%) bwd_opt_ms={:.2} ({:.1}%)",
        100.0 * fwd_ms / total_ms.max(1e-6),
        total_ms - fwd_ms,
        100.0 * (total_ms - fwd_ms) / total_ms.max(1e-6),
    );
    for (name, cnt, ms) in rows_p.into_iter().take(20) {
        println!(
            "  mhc {:24} calls={cnt:4} ms={ms:7.2} ({:5.1}%)",
            name,
            100.0 * ms / total_ms.max(1e-6),
        );
    }
    Ok(())
}

/// CPU-only pure-Rust Tile IR bytecode assembly audit against NVIDIA's
/// `tileiras` (`baux-cuda tile-audit`).
pub fn run_audit(args: &[String]) -> CudaResult<()> {
    let mut sms: Vec<u32> = Vec::new();
    let mut i = 0;
    while i < args.len() {
        if args[i] == "--sm" && i + 1 < args.len() {
            let sm: u32 = args[i + 1]
                .trim_start_matches("sm_")
                .parse()
                .map_err(|e| format!("invalid --sm {}: {e}", args[i + 1]))?;
            sms.push(sm);
            i += 2;
        } else {
            i += 1;
        }
    }
    if sms.is_empty() {
        sms.extend_from_slice(&[80, 90, 100]);
    }
    let bin = find_tileiras();
    let avail = probe_tileiras().ok_or_else(|| {
        format!(
            "tileiras not found at {} (requires CUDA 13.2/13.3+)",
            bin.display()
        )
    })?;
    let tags: Vec<&'static str> = avail.iter().map(|v| v.tag()).collect();
    println!(
        "tile-audit: tileiras={} versions=[{}] sms={sms:?}",
        bin.display(),
        tags.join(", ")
    );
    let started = Instant::now();
    let specs = audit_specs();
    let mut jobs: Vec<(u32, TileIrVersion, &'static str, Vec<u8>)> = Vec::new();
    for &sm in &sms {
        let ver = pick_version(sm / 10, sm % 10, &avail)
            .ok_or_else(|| format!("no compatible Tile IR version for sm_{sm}"))?;
        for spec in &specs {
            let bc = tileir::emit_bytecode(spec, sm, ver)?;
            jobs.push((sm, ver, spec.name, bc));
        }
    }
    let audit_len = jobs.len();
    // Pre-warm Hopper/Blackwell training schedules and div=16 alignment into
    // TILEIR_CACHE_DIR so GPU workers load pre-assembled cubins directly.
    if cache_dir().is_some() {
        use baux_opt::semantics::ir::Pattern;
        let train_sched = TileSchedule {
            bm: 128,
            bn: 128,
            bk: 64,
            swizzle_log: 2,
            load_latency: 4,
            ..TileSchedule::default()
        };
        let mut warm_specs = canonical_train();
        warm_specs.extend(mhc_specs());
        for &sm in &sms {
            if sm < 90 {
                continue;
            }
            if let Some(ver) = pick_version(sm / 10, sm % 10, &avail) {
                for spec in &warm_specs {
                    let mut ks = spec.clone();
                    ks.schedule = train_sched;
                    if let Ok(bc) = tileir::emit_bytecode(&ks, sm, ver) {
                        jobs.push((sm, ver, ks.name, bc));
                    }
                    if matches!(
                        ks.pattern,
                        Pattern::Gemm { .. }
                            | Pattern::FlashAttn { .. }
                            | Pattern::SparseAttnPull { .. }
                            | Pattern::RaggedGemm { .. }
                            | Pattern::Map { .. }
                    ) && let Ok(bc) = tileir::emit_aligned(&ks, sm, ver, 16)
                    {
                        jobs.push((sm, ver, ks.name, bc));
                    }
                }
            }
        }
    }
    let batch: Vec<(u32, &[u8])> = jobs
        .iter()
        .map(|(sm, _, _, bc)| (*sm, bc.as_slice()))
        .collect();
    let (cubins, hits, misses) = assemble_batch(&batch);
    let mut totals: HashMap<u32, (TileIrVersion, usize)> = HashMap::new();
    for ((sm, ver, name, _), res) in jobs[..audit_len].iter().zip(&cubins[..audit_len]) {
        let cubin = res.as_ref().map_err(Clone::clone)?;
        if !cubin.starts_with(&ELF_MAGIC) {
            return Err(format!("sm_{sm} {name}: non-ELF cubin"));
        }
        totals
            .entry(*sm)
            .and_modify(|e| e.1 += cubin.len())
            .or_insert((*ver, cubin.len()));
    }
    for &sm in &sms {
        if let Some((ver, total_cubin)) = totals.get(&sm) {
            println!(
                "tile-audit: sm_{sm} ver={} kernels={} cubin_bytes={total_cubin} ok",
                ver.tag(),
                specs.len()
            );
        }
    }
    println!(
        "tile-audit: total={} hits={hits} misses={misses} elapsed_ms={}",
        jobs.len(),
        started.elapsed().as_millis()
    );
    Ok(())
}

enum DevBuf {
    F32(DeviceBuffer<f32>),
    F16(DeviceBuffer<u16>),
    Bf16(DeviceBuffer<u16>),
    U32(DeviceBuffer<u32>),
}

impl DevBuf {
    fn ptr(&self) -> u64 {
        match self {
            Self::F32(b) => b.cu_deviceptr(),
            Self::F16(b) | Self::Bf16(b) => b.cu_deviceptr(),
            Self::U32(b) => b.cu_deviceptr(),
        }
    }
}

pub(crate) fn encode_bf16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    if v.is_nan() {
        ((bits >> 16) as u16) | 0x0040
    } else {
        let round = bits.wrapping_add(0x7fff + ((bits >> 16) & 1));
        (round >> 16) as u16
    }
}

pub(crate) fn decode_bf16_bits(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

fn pos_vals(len: usize, seed: u64, lo: f32, span: f32) -> Vec<f32> {
    fill_vec(len, seed, 0.5)
        .into_iter()
        .map(|v| lo + (v + 0.5) * span)
        .collect()
}

fn max_diff(got: &[f32], want: &[f32], label: &str) -> CudaResult<f32> {
    if got.len() != want.len() {
        return Err(format!(
            "tile-parity {label}: len mismatch {} vs {}",
            got.len(),
            want.len()
        ));
    }
    let mut err = 0.0f32;
    for (idx, (&g, &w)) in got.iter().zip(want).enumerate() {
        if !g.is_finite() || !w.is_finite() {
            return Err(format!(
                "tile-parity {label}: non-finite at [{idx}] got={g} cpu={w}"
            ));
        }
        err = err.max((g - w).abs());
    }
    Ok(err)
}

struct ParityCtx<'a> {
    ctx: &'a Arc<CudaContext>,
    stream: &'a Arc<CudaStream>,
    ver: TileIrVersion,
    passed: usize,
}

impl ParityCtx<'_> {
    fn check_spec(
        &mut self,
        spec: &KernelSpec,
        env: &[(&str, u32)],
        scalars: &[f32],
        bufs: &[Vec<f32>],
        tol: f32,
    ) -> CudaResult<()> {
        let u32s = vec![Vec::<u32>::new(); spec.bufs.len()];
        self.check_spec_u32(spec, env, scalars, bufs, &u32s, tol)
    }

    fn check_spec_u32(
        &mut self,
        spec: &KernelSpec,
        env: &[(&str, u32)],
        scalars: &[f32],
        bufs: &[Vec<f32>],
        u32s: &[Vec<u32>],
        tol: f32,
    ) -> CudaResult<()> {
        if bufs.len() != spec.bufs.len() || u32s.len() != spec.bufs.len() {
            return Err(format!(
                "tile-parity {}: expected {} buffers, got f={} u={}",
                spec.name,
                spec.bufs.len(),
                bufs.len(),
                u32s.len(),
            ));
        }
        let module = TileModule::from_spec(self.ctx.clone(), spec, self.ver)?;
        let (regs, smem, local) = module.audit_func(spec.name)?;
        if local > 0 {
            return Err(format!(
                "tile-parity {}: local spill {local} B > 0",
                spec.name
            ));
        }

        let mut init_bufs: Vec<Vec<f32>> = Vec::with_capacity(spec.bufs.len());
        for (b, data) in spec.bufs.iter().zip(bufs) {
            if b.dtype == DType::F16 {
                init_bufs.push(data.iter().map(|&v| f16::from_f32(v).to_f32()).collect());
            } else if b.dtype == DType::Bf16 {
                init_bufs.push(
                    data.iter()
                        .map(|&v| decode_bf16_bits(encode_bf16_bits(v)))
                        .collect(),
                );
            } else {
                init_bufs.push(data.clone());
            }
        }
        let mut cpu_bufs = init_bufs.clone();
        cpu::eval_kernel(spec, env, scalars, &mut cpu_bufs, u32s)?;

        let mut dev_bufs: Vec<DevBuf> = Vec::with_capacity(spec.bufs.len());
        for (idx, (b, data)) in spec.bufs.iter().zip(&init_bufs).enumerate() {
            let db = match b.dtype {
                DType::F32 => DevBuf::F32(upload(self.stream, data)?),
                DType::F16 => {
                    let bits: Vec<u16> = data.iter().map(|&v| f16::from_f32(v).to_bits()).collect();
                    DevBuf::F16(upload(self.stream, &bits)?)
                }
                DType::Bf16 => {
                    let bits: Vec<u16> = data.iter().map(|&v| encode_bf16_bits(v)).collect();
                    DevBuf::Bf16(upload(self.stream, &bits)?)
                }
                DType::U32 | DType::I32 => DevBuf::U32(upload(self.stream, &u32s[idx])?),
                other => {
                    return Err(format!(
                        "tile-parity {}: unsupported buffer dtype {other:?} for '{}'",
                        spec.name, b.name
                    ));
                }
            };
            dev_bufs.push(db);
        }

        let ptrs: Vec<u64> = dev_bufs.iter().map(DevBuf::ptr).collect();
        module.launch(self.stream, spec, env, scalars, &ptrs)?;
        self.stream.synchronize().map_err(cuda_error)?;

        let mut max_err = 0.0f32;
        for (idx, b) in spec.bufs.iter().enumerate() {
            if !matches!(b.access, Access::Write | Access::ReadWrite) {
                continue;
            }
            let want = &cpu_bufs[idx];
            let got = match &dev_bufs[idx] {
                DevBuf::F32(db) => read_prefix(db, self.stream, want.len())?,
                DevBuf::F16(db) => read_prefix(db, self.stream, want.len())?
                    .into_iter()
                    .map(|bits| f16::from_bits(bits).to_f32())
                    .collect(),
                DevBuf::Bf16(db) => read_prefix(db, self.stream, want.len())?
                    .into_iter()
                    .map(decode_bf16_bits)
                    .collect(),
                DevBuf::U32(_) => {
                    return Err(format!(
                        "tile-parity {}: unexpected writable integer buffer '{}'",
                        spec.name, b.name
                    ));
                }
            };
            let label = format!("{}/{}", spec.name, b.name);
            max_err = max_err.max(max_diff(&got, want, &label)?);
        }
        if max_err > tol {
            return Err(format!(
                "tile-parity {} failed: max_err={max_err:.3e} > tol={tol:.3e}",
                spec.name
            ));
        }
        println!(
            "tile-parity {:22} regs={regs:3} smem={smem:6}B local={local}B max_err={max_err:.3e} ok",
            spec.name
        );
        self.passed += 1;
        Ok(())
    }

    fn check_topk(&mut self) -> CudaResult<()> {
        let (rows, cols, k) = (4u32, 300u32, 5u32);
        let env = [("rows", rows), ("cols", cols), ("k", k)];
        let inp = fill_vec((rows * cols) as usize, 701, 2.0);
        let out_len = (rows * k) as usize;
        for spec in [bo::bo_topk(false), bo::bo_topk(true)] {
            self.check_spec(
                &spec,
                &env,
                &[],
                &[inp.clone(), vec![0.0; out_len], vec![0.0; out_len]],
                1e-4,
            )?;
        }
        Ok(())
    }

    fn check_segment(&mut self) -> CudaResult<()> {
        let (segs, ln, tot) = (4u32, 64u32, 200u32);
        let env = [
            ("segments", segs),
            ("segments_p1", segs + 1),
            ("lane", ln),
            ("total", tot),
        ];
        let off = vec![0u32, 50, 83, 137, 200];
        for spec in [
            ops::segment_reduce(ReduceOp::Sum),
            ops::segment_reduce(ReduceOp::Max),
        ] {
            self.check_spec_u32(
                &spec,
                &env,
                &[],
                &[
                    fill_vec(tot as usize, 901, 1.0),
                    vec![],
                    vec![0.0; segs as usize],
                ],
                &[vec![], off.clone(), vec![]],
                1e-4,
            )?;
        }
        Ok(())
    }

    fn check_scan(&mut self) -> CudaResult<()> {
        let (rows, steps, lane) = (3u32, 40u32, 33u32);
        let env = [("rows", rows), ("steps", steps), ("lane", lane)];
        let n = (rows * steps * lane) as usize;
        self.check_spec(
            &ops::scan_lin(),
            &env,
            &[],
            &[
                fill_vec(n, 1101, 0.45),
                fill_vec(n, 1102, 1.0),
                fill_vec((rows * lane) as usize, 1103, 1.0),
                vec![0.0; n],
            ],
            1e-4,
        )
    }

    fn check_diff(&mut self) -> CudaResult<()> {
        let (rows, width, vocab) = (8u32, 64u32, 128u32);
        let envw = [("rows", rows), ("width", width), ("vocab", vocab)];
        let toks = vec![5u32, u32::MAX, 9, 0, 99, 42, u32::MAX, 7];
        let alpha = vec![0.7f32, 0.0, 1.0, 0.25, 0.5, 0.0, 0.0, 0.1];
        let rw = (rows * width) as usize;
        let rv = (rows * vocab) as usize;
        self.check_spec_u32(
            &ops::diff_blend(),
            &envw,
            &[],
            &[
                vec![],
                alpha.clone(),
                fill_vec((vocab * width) as usize, 1201, 1.0),
                fill_vec(width as usize, 1202, 0.5),
                vec![0.0; rw],
            ],
            &[toks, vec![], vec![], vec![], vec![]],
            1e-4,
        )?;
        let env2 = [("rows", rows), ("width", width)];
        self.check_spec(
            &ops::diff_scale(),
            &env2,
            &[],
            &[
                fill_vec(rw, 1203, 1.0),
                alpha.clone(),
                vec![0.0; rows as usize],
            ],
            1e-4,
        )?;
        self.check_spec(
            &ops::diff_apply(),
            &env2,
            &[],
            &[
                fill_vec(rw, 1204, 1.0),
                fill_vec(rows as usize, 1205, 1.0),
                vec![0.0; rw],
            ],
            1e-4,
        )?;
        let envv = [("rows", rows), ("vocab", vocab)];
        let logits = fill_vec(rv, 1206, 2.0);
        let maxb = fill_vec(rows as usize, 1207, 1.0);
        self.check_spec(
            &ops::diff_max(),
            &envv,
            &[],
            &[logits.clone(), vec![0.0; rows as usize]],
            1e-4,
        )?;
        self.check_spec(
            &ops::diff_score(),
            &envv,
            &[0.7],
            &[
                logits.clone(),
                maxb.clone(),
                // Uniforms in (0, 1) for the on-device Gumbel transform.
                fill_vec(rv, 1208, 1.0)
                    .into_iter()
                    .map(|x| x * 0.25 + 0.5)
                    .collect(),
                vec![0.0; rv],
            ],
            1e-4,
        )?;
        // 128-term f32 exp-sum: tree-vs-sequential reduction order noise
        // is ~2e-4 absolute (total magnitude ~10-40, relative ~1e-5).
        self.check_spec(
            &ops::diff_sum(),
            &envv,
            &[0.7],
            &[logits.clone(), maxb.clone(), vec![0.0; rows as usize]],
            1e-3,
        )?;
        let envk = [("rows", rows), ("cols", vocab), ("k", 1u32)];
        self.check_spec(
            &bo::bo_topk(true),
            &envk,
            &[],
            &[
                fill_vec(rv, 1209, 2.0),
                vec![0.0; rows as usize],
                vec![0.0; rows as usize],
            ],
            1e-4,
        )?;
        self.check_spec(
            &ops::diff_prob(),
            &envv,
            &[0.7],
            &[
                logits,
                maxb,
                fill_vec(rows as usize, 1210, 4.0),
                (0..rows).map(|r| (r * 7 % vocab) as f32).collect(),
                vec![0.0; rows as usize],
            ],
            // Inherits diff_sum reduction-order noise via the denominator.
            1e-3,
        )?;
        let (hd, d) = (128u32, 64u32);
        let envh = [("rows", rows), ("hd", hd), ("d", d)];
        // TF32 tensor-core accumulation (K=128): observed ~7e-4; the
        // established Gemm parity precedent (check_gemms) uses 5e-2.
        self.check_spec(
            &ops::diff_pool(),
            &envh,
            &[],
            &[
                fill_vec((rows * hd) as usize, 1211, 1.0),
                fill_vec((hd * d) as usize, 1212, 0.2),
                vec![0.0; rw],
            ],
            2e-3,
        )?;
        let envd = [("rows", rows), ("d", d)];
        self.check_spec(
            &ops::diff_proj(),
            &envd,
            &[],
            &[
                fill_vec(rw, 1213, 1.0),
                fill_vec((d * d) as usize, 1214, 0.2),
                vec![0.0; rw],
            ],
            // TF32 tensor-core accumulation (K=64), see diff_pool note.
            5e-3,
        )?;
        self.check_spec(
            &ops::diff_scatter(),
            &envh,
            &[],
            &[fill_vec(rw, 1215, 1.0), vec![0.0; (rows * hd) as usize]],
            1e-4,
        )
    }

    fn check_knn(&mut self) -> CudaResult<()> {
        let (q, n, d, k) = (4u32, 200u32, 32u32, 8u32);
        let qk = q * n;
        let env = [("qk", qk), ("q", q), ("n", n), ("d", d)];
        let qidx: Vec<u32> = (0..qk).map(|i| i / n).collect();
        self.check_spec_u32(
            &ops::knn_dist(),
            &env,
            &[],
            &[
                fill_vec((qk * d) as usize, 1301, 1.0),
                fill_vec((q * d) as usize, 1302, 1.0),
                vec![],
                vec![0.0; qk as usize],
            ],
            &[vec![], vec![], qidx, vec![]],
            1e-4,
        )?;
        let envk = [("rows", q), ("cols", n), ("k", k)];
        self.check_spec(
            &bo::bo_topk(false),
            &envk,
            &[],
            &[
                fill_vec(qk as usize, 1303, 2.0),
                vec![0.0; (q * k) as usize],
                vec![0.0; (q * k) as usize],
            ],
            1e-4,
        )
    }

    fn check_maps(&mut self) -> CudaResult<()> {
        let (m, n) = (64u32, 96u32);
        let env = [("m", m), ("n", n)];
        let len = (m * n) as usize;
        self.check_spec(
            &ops::axpby(),
            &env,
            &[1.25, -0.75, 0.5],
            &[
                fill_vec(len, 101, 1.0),
                fill_vec(len, 102, 1.0),
                vec![0.0; len],
            ],
            1e-4,
        )?;

        let (pm, pn) = (48u32, 80u32);
        let penv = [("m", pm), ("n", pn)];
        let plen = (pm * pn) as usize;
        self.check_spec(
            &ops::polya_step(),
            &penv,
            &[0.5, 0.9, 0.25, 0.05, 0.01],
            &[
                fill_vec(plen, 201, 1.0),
                fill_vec(plen, 202, 1.0),
                fill_vec(plen, 203, 1.0),
                pos_vals(pn as usize, 204, 0.1, 2.0),
                vec![0.0; plen],
                vec![0.0; plen],
            ],
            1e-4,
        )?;

        self.check_spec(
            &ops::gaussian_nll(),
            &env,
            &[1e-3],
            &[
                fill_vec(len, 301, 0.5),
                fill_vec(len, 302, 1.5),
                fill_vec(len, 303, 0.5),
                vec![0.0; len],
            ],
            1e-4,
        )?;

        self.check_spec(
            &ops::pinball_loss(),
            &env,
            &[],
            &[
                fill_vec(len, 401, 1.0),
                fill_vec(len, 402, 1.0),
                pos_vals(n as usize, 403, 0.05, 0.9),
                vec![0.0; len],
            ],
            1e-4,
        )?;

        self.check_spec(
            &ops::huber_loss(),
            &env,
            &[0.5],
            &[
                fill_vec(len, 501, 1.0),
                fill_vec(len, 502, 1.0),
                vec![0.0; len],
            ],
            1e-4,
        )
    }

    fn check_reduces(&mut self) -> CudaResult<()> {
        let (m, n) = (32u32, 300u32);
        let env = [("m", m), ("n", n)];
        let x = fill_vec((m * n) as usize, 601, 2.0);
        let w = fill_vec(n as usize, 602, 1.0);
        self.check_spec(
            &ops::lse_max(),
            &env,
            &[],
            &[x.clone(), vec![0.0; m as usize]],
            1e-4,
        )?;

        let mut rowmax = Vec::with_capacity(m as usize);
        for r in 0..m as usize {
            let row = &x[r * n as usize..(r + 1) * n as usize];
            rowmax.push(row.iter().copied().fold(f32::NEG_INFINITY, f32::max));
        }
        self.check_spec(
            &ops::lse_row(),
            &env,
            &[],
            &[
                x.clone(),
                rowmax,
                vec![0.0; m as usize],
                vec![0.0; m as usize],
            ],
            1e-3,
        )?;

        self.check_spec(
            &ops::rms_norm(),
            &env,
            &[1.0 / (n as f32), 1e-5],
            &[x, w, vec![0.0; m as usize], vec![0.0; (m * n) as usize]],
            1e-3,
        )?;

        let (outer, reduce, inner) = (4u32, 16u32, 96u32);
        let aenv = [("outer", outer), ("reduce", reduce), ("inner", inner)];
        let out_len = (outer * inner) as usize;
        self.check_spec(
            &ops::axis_stats(),
            &aenv,
            &[],
            &[
                fill_vec((outer * reduce * inner) as usize, 701, 1.5),
                vec![0.0; out_len],
                vec![0.0; out_len],
            ],
            1e-3,
        )
    }

    fn check_gemms(&mut self) -> CudaResult<()> {
        let def = TileSchedule::default();
        let (batch, m, n, k) = (3u32, 72u32, 84u32, 100u32);
        let env = [("batch", batch), ("m", m), ("n", n), ("k", k)];
        let a = fill_vec((batch * m * k) as usize, 801, 0.5);
        let b = fill_vec((batch * k * n) as usize, 802, 0.5);
        let c_init = fill_vec((batch * m * n) as usize, 803, 0.25);
        let c_zero = vec![0.0f32; (batch * m * n) as usize];

        for (ta, tb, accum) in [
            (false, false, false),
            (false, true, false),
            (true, false, false),
            (true, true, false),
            (true, false, true),
        ] {
            let spec = ops::bgemm(ta, tb, accum, def);
            let c0 = if accum {
                c_init.clone()
            } else {
                c_zero.clone()
            };
            self.check_spec(&spec, &env, &[0.75], &[a.clone(), b.clone(), c0], 5e-2)?;
        }
        self.check_spec(&swz_bgemm(def), &env, &[0.75], &[a, b, c_zero], 5e-2)?;

        let (hb, hm, hn, hk) = (2u32, 64u32, 96u32, 64u32);
        let henv = [("batch", hb), ("m", hm), ("n", hn), ("k", hk)];
        let ha = fill_vec((hb * hm * hk) as usize, 811, 0.5);
        let h_rhs = fill_vec((hb * hk * hn) as usize, 812, 0.5);
        let hc = vec![0.0f32; (hb * hm * hn) as usize];
        self.check_spec(
            &f16_bgemm(def),
            &henv,
            &[1.0],
            &[ha.clone(), h_rhs.clone(), hc.clone()],
            5e-2,
        )?;
        for (ta, tb) in [(false, false), (false, true), (true, false)] {
            self.check_spec(
                &ops::bgemm_half(ta, tb, false, def),
                &henv,
                &[],
                &[ha.clone(), h_rhs.clone(), hc.clone()],
                5e-2,
            )?;
            self.check_spec(
                &ops::bgemm_bf16(ta, tb, false, def),
                &henv,
                &[],
                &[ha.clone(), h_rhs.clone(), hc.clone()],
                8e-2,
            )?;
        }
        self.check_spec(
            &ops::cast_f16(),
            &[("m", hm), ("n", hk)],
            &[],
            &[ha.clone(), vec![0.0; (hm * hk) as usize]],
            1e-3,
        )?;
        self.check_spec(
            &ops::cast_bf16(),
            &[("m", hm), ("n", hk)],
            &[],
            &[ha.clone(), vec![0.0; (hm * hk) as usize]],
            1e-2,
        )?;
        self.check_spec(
            &ops::ftu_tau(),
            &[("n", 32)],
            &[5.0],
            &[vec![2.5; 32], vec![0.0], vec![0.0]],
            1e-5,
        )?;

        let bias = fill_vec(hn as usize, 813, 0.25);
        self.check_spec(
            &ops::gemm_epilogue(def),
            &henv,
            &[0.5],
            &[ha, h_rhs, bias, hc],
            5e-2,
        )
    }

    fn check_attns(&mut self) -> CudaResult<()> {
        let def = TileSchedule::default();
        let (heads, seq_q, seq_kv, hd) = (2u32, 48u32, 64u32, 64u32);
        let env = [
            ("heads", heads),
            ("seq_q", seq_q),
            ("seq_kv", seq_kv),
            ("head_dim", hd),
        ];
        let scale = 1.0f32 / 8.0;
        let q = fill_vec((heads * seq_q * hd) as usize, 901, 0.5);
        let k = fill_vec((heads * seq_kv * hd) as usize, 902, 0.5);
        let v = fill_vec((heads * seq_kv * hd) as usize, 903, 0.5);
        let out = vec![0.0f32; (heads * seq_q * hd) as usize];
        for causal in [false, true] {
            self.check_spec(
                &ops::flash_attn(causal, def),
                &env,
                &[scale],
                &[q.clone(), k.clone(), v.clone(), out.clone()],
                5e-2,
            )?;
        }
        // Single-CTA 32x32 fused SRAM [Li24] SPD whitener + inverse
        // (`ops::spd_tiny`).
        let (sb, sd, ssteps) = (4u32, 24u32, 20u32);
        let sdd = (sd * sd) as usize;
        let mut g_spd = vec![0.0f32; sb as usize * sdd];
        for b in 0..sb as usize {
            let v: Vec<f32> = (0..sd as usize)
                .map(|i| (((i + b * 3) as f32 * 0.41).sin()) / (sd as f32).sqrt())
                .collect();
            for i in 0..sd as usize {
                for j in 0..sd as usize {
                    let diag = if i == j { 0.5 + 0.1 * (i as f32) } else { 0.0 };
                    g_spd[b * sdd + i * sd as usize + j] = diag + 25.0 * v[i] * v[j];
                }
            }
        }
        self.check_spec(
            &ops::spd_tiny(def),
            &[("batch", sb), ("dim", sd), ("steps", ssteps)],
            &[1.0e-3, 1.0e-4],
            &[
                g_spd,
                vec![0.0; sb as usize * sdd],
                vec![0.0; sb as usize * sdd],
            ],
            5e-3,
        )?;
        // spd_tiny edge cases: NaN/Inf input sanitization, d=1, d=32, tol=0.0,
        // steps=1.
        let mut g_bad = vec![0.0f32; 16];
        for i in 0..4 {
            g_bad[i * 4 + i] = 2.0;
        }
        g_bad[0] = f32::NAN;
        g_bad[5] = f32::INFINITY;
        g_bad[2] = f32::NEG_INFINITY;
        self.check_spec(
            &ops::spd_tiny(def),
            &[("batch", 1), ("dim", 4), ("steps", 20)],
            &[1.0e-2, 1.0e-4],
            &[g_bad, vec![0.0; 16], vec![0.0; 16]],
            1e-4,
        )?;
        self.check_spec(
            &ops::spd_tiny(def),
            &[("batch", 2), ("dim", 1), ("steps", 16)],
            &[1.0e-3, 1.0e-5],
            &[vec![4.0, 0.25], vec![0.0; 2], vec![0.0; 2]],
            1e-5,
        )?;
        let mut g32 = vec![0.0f32; 32 * 32];
        for i in 0..32 {
            for j in 0..32 {
                let d2 = ((i as f32 - j as f32) * 0.25).powi(2);
                g32[i * 32 + j] = (-0.5 * d2).exp();
            }
        }
        self.check_spec(
            &ops::spd_tiny(def),
            &[("batch", 1), ("dim", 32), ("steps", 32)],
            &[1.0e-2, 0.0],
            &[g32.clone(), vec![0.0; 1024], vec![0.0; 1024]],
            5e-3,
        )?;
        self.check_spec(
            &ops::spd_tiny(def),
            &[("batch", 1), ("dim", 32), ("steps", 1)],
            &[1.0e-2, 1.0e-4],
            &[g32, vec![0.0; 1024], vec![0.0; 1024]],
            1e-4,
        )?;
        // Steady-state timing and ill-conditioned residual comparison: 6-term
        // Ozaki (`relax_fp=false`, default) vs 3-term Markidis
        // (`relax_fp=true`) in `spd_tiny` (batch=256, d=16, steps=20,
        // duplicate-row cond ~ 1e4).
        {
            let (b_n, d_n, st_n) = (256u32, 16u32, 20u32);
            let mut g_b = vec![0.0f32; (b_n * d_n * d_n) as usize];
            for bi in 0..b_n as usize {
                for i in 0..d_n as usize {
                    let si = if i == 1 { 0 } else { i };
                    for j in 0..d_n as usize {
                        let sj = if j == 1 { 0 } else { j };
                        let d2 = ((si as f32 - sj as f32) * 0.35).powi(2);
                        g_b[bi * 256 + i * 16 + j] = (-0.5 * d2).exp();
                    }
                }
            }
            let dg = upload(self.stream, &g_b)?;
            let dq = upload(self.stream, &vec![0.0f32; g_b.len()])?;
            let di = upload(self.stream, &vec![0.0f32; g_b.len()])?;
            let ptrs = [dg.cu_deviceptr(), dq.cu_deviceptr(), di.cu_deviceptr()];
            let env = [("batch", b_n), ("dim", d_n), ("steps", st_n)];
            let mut fast_sched = def;
            fast_sched.relax_fp = true;
            for (tag, sched) in [("ozaki6", def), ("markidis3", fast_sched)] {
                let spec = ops::spd_tiny(sched);
                let module = TileModule::from_spec(self.ctx.clone(), &spec, self.ver)?;
                let func = module.get_func(spec.name)?;
                let (regs, smem, local) = module.audit_func(spec.name)?;
                for _ in 0..5 {
                    module.launch_func(func, self.stream, &spec, &env, &[1.0e-3, 1.0e-4], &ptrs)?;
                }
                self.stream.synchronize().map_err(cuda_error)?;
                let t0 = Instant::now();
                for _ in 0..100 {
                    module.launch_func(func, self.stream, &spec, &env, &[1.0e-3, 1.0e-4], &ptrs)?;
                }
                self.stream.synchronize().map_err(cuda_error)?;
                let us = t0.elapsed().as_secs_f64() * 1.0e6 / 100.0;
                // Measure ill-conditioned Kriging residual `||S * K^{-1} -
                // I||_F` on batch 0.
                let mut inv0 = vec![0.0f32; 256];
                // SAFETY: `inv0` has 256 initialized f32 slots (`256 * 4`
                // bytes) and `synchronize()` completes before `inv0` is read.
                unsafe {
                    cuda_core::simt::memory::memcpy_dtoh_async(
                        inv0.as_mut_ptr(),
                        di.cu_deviceptr(),
                        256 * std::mem::size_of::<f32>(),
                        self.stream.cu_stream(),
                    )
                    .map_err(cuda_error)?;
                }
                self.stream.synchronize().map_err(cuda_error)?;
                let tr0: f64 = (0..16).map(|i| f64::from(g_b[i * 16 + i])).sum();
                let tau0 = (1.0e-3 * tr0 / 16.0).max(1.0e-9);
                let mut res_sq = 0.0f64;
                for i in 0..16 {
                    for j in 0..16 {
                        let mut acc = 0.0f64;
                        for k in 0..16 {
                            let s_ik = f64::from(g_b[i * 16 + k]) + if i == k { tau0 } else { 0.0 };
                            acc += s_ik * f64::from(inv0[k * 16 + j]);
                        }
                        let diff = acc - if i == j { 1.0 } else { 0.0 };
                        res_sq += diff * diff;
                    }
                }
                let res_f = res_sq.sqrt();
                println!(
                    "tile-parity spd_tiny_bench         {tag:9} regs={regs:3} smem={smem:5}B local={local}B b=256 d=16 steps=20 avg={us:.1}us res_f={res_f:.3e} ok"
                );
            }
        }
        Ok(())
    }

    fn check_sparse(&mut self) -> CudaResult<()> {
        let def = TileSchedule::default();

        // 1. `ops::lbl_accum` (`CsrAccum`, including zero-count slots).
        {
            let (width, vocab, nrows) = (64u32, 48u32, 20u32);
            let uniq = vec![3u32, 17, 5, 47, 0, 22, 31];
            let cnt = vec![3u32, 0, 5, 1, 4, 2, 6];
            let slots = uniq.len() as u32;
            let off: Vec<u32> = cnt
                .iter()
                .scan(0u32, |acc, &c| {
                    let cur = *acc;
                    *acc += c;
                    Some(cur)
                })
                .collect();
            let total: u32 = cnt.iter().sum();
            let rows: Vec<u32> = (0..total).map(|i| (i * 7 + 3) % nrows).collect();
            let dst0 = fill_vec((width * vocab) as usize, 941, 0.5);
            let src = fill_vec((nrows * width) as usize, 942, 0.5);
            let env = [
                ("width", width),
                ("vocab", vocab),
                ("slots", slots),
                ("tokens", nrows),
                ("pairs", total),
            ];
            let u32s = vec![vec![], uniq, vec![], off, cnt, rows];
            self.check_spec_u32(
                &ops::lbl_accum(),
                &env,
                &[-0.25],
                &[dst0, vec![], src, vec![], vec![], vec![]],
                &u32s,
                1e-4,
            )?;
        }

        // 2. `ops::ragged_gemm` (NN, NT, NT+accum with an empty expert).
        {
            let (experts, rows, n, k) = (5u32, 48u32, 40u32, 32u32);
            let off = vec![0u32, 17, 50, 50, 53, 89];
            let tokens = *off.last().unwrap_or(&0);
            let tok: Vec<u32> = (0..tokens).map(|p| (p * 7 + 3) % rows).collect();
            let a = fill_vec((rows * k) as usize, 951, 0.4);
            let b = fill_vec((experts * k * n) as usize, 952, 0.4);
            let c0 = fill_vec((tokens * n) as usize, 953, 0.4);
            let env = [
                ("experts", experts),
                ("experts_p1", experts + 1),
                ("rows", rows),
                ("tokens", tokens),
                ("n", n),
                ("k", k),
            ];
            let u32s = vec![vec![], vec![], vec![], off, tok];
            for (tb, accum) in [(false, false), (true, false), (true, true)] {
                self.check_spec_u32(
                    &ops::ragged_gemm(tb, accum, def),
                    &env,
                    &[0.8],
                    &[a.clone(), b.clone(), c0.clone(), vec![], vec![]],
                    &u32s,
                    5e-2,
                )?;
            }
        }

        // 3. `ops::sparse_attn` and `ops::sparse_pull` (GQA + duplicate sel blocks).
        {
            let (heads, kv_heads, sq, sk, hd, bs, sel_k) =
                (8u32, 2u32, 32u32, 64u32, 64u32, 16u32, 3u32);
            let qb = sq.div_ceil(bs);
            let q = fill_vec((heads * sq * hd) as usize, 961, 0.4);
            let k = fill_vec((kv_heads * sk * hd) as usize, 962, 0.4);
            let v = fill_vec((kv_heads * sk * hd) as usize, 963, 0.4);
            let do_in = fill_vec((heads * sq * hd) as usize, 964, 0.4);
            let sel_fwd = vec![0u32, 2, 3, 0, 1, 3];
            let cnt_fwd = vec![2u32, 3];
            let scale = 1.0f32 / (hd as f32).sqrt();
            let env = [
                ("heads", heads),
                ("kv_heads", kv_heads),
                ("seq_q", sq),
                ("seq_kv", sk),
                ("head_dim", hd),
                ("block_size", bs),
                ("sel_k", sel_k),
                ("q_blocks", qb),
            ];
            for causal in [false, true] {
                let mut u32_fwd = vec![vec![]; 6];
                u32_fwd[3] = sel_fwd.clone();
                u32_fwd[4] = cnt_fwd.clone();
                self.check_spec_u32(
                    &ops::sparse_attn(causal, def),
                    &env,
                    &[scale],
                    &[
                        q.clone(),
                        k.clone(),
                        v.clone(),
                        vec![],
                        vec![],
                        vec![0.0; (heads * sq * hd) as usize],
                    ],
                    &u32_fwd,
                    5e-2,
                )?;
                // Include duplicate block index `1` in block 0 to exercise
                // `k_mult`.
                let mut u32_pull = vec![vec![]; 9];
                u32_pull[4] = vec![1u32, 1, 2, 0, 2, 3];
                u32_pull[5] = vec![3u32, 2];
                self.check_spec_u32(
                    &ops::sparse_pull(causal, def),
                    &env,
                    &[scale],
                    &[
                        q.clone(),
                        k.clone(),
                        v.clone(),
                        do_in.clone(),
                        vec![],
                        vec![],
                        vec![0.0; (heads * sq * hd) as usize],
                        vec![0.0; (kv_heads * sk * hd) as usize],
                        vec![0.0; (kv_heads * sk * hd) as usize],
                    ],
                    &u32_pull,
                    5e-2,
                )?;
                // Verify `ops::sparse_lse` + `ops::sparse_bwd` (with duplicate
                // `sel` index and both F32 & BF16 dtypes).
                let slse = ops::sparse_lse(causal, def);
                let mut u32_lse = vec![vec![]; 7];
                u32_lse[3] = vec![1u32, 1, 2, 0, 2, 3];
                u32_lse[4] = vec![3u32, 2];
                let mut bufs_lse = vec![
                    q.clone(),
                    k.clone(),
                    v.clone(),
                    vec![],
                    vec![],
                    vec![0.0; (heads * sq * hd) as usize],
                    vec![0.0; (heads * sq) as usize],
                ];
                self.check_spec_u32(&slse, &env, &[scale], &bufs_lse, &u32_lse, 5e-2)?;
                cpu::eval_kernel(&slse, &env, &[scale], &mut bufs_lse, &u32_lse)?;
                let out_s = bufs_lse[5].clone();
                let lse_s = bufs_lse[6].clone();
                let mut d_dot = vec![0.0f32; (heads * sq) as usize];
                for r in 0..(heads * sq) as usize {
                    let mut s = 0.0f32;
                    for dd in 0..hd as usize {
                        s += out_s[r * hd as usize + dd] * do_in[r * hd as usize + dd];
                    }
                    d_dot[r] = s;
                }
                let mut u32_bwd = vec![vec![]; 11];
                u32_bwd[4] = u32_lse[3].clone();
                u32_bwd[5] = u32_lse[4].clone();
                let bufs_bwd = vec![
                    q.clone(),
                    k.clone(),
                    v.clone(),
                    do_in.clone(),
                    vec![],
                    vec![],
                    vec![0.0; (heads * sq * hd) as usize],
                    vec![0.0; (kv_heads * sk * hd) as usize],
                    vec![0.0; (kv_heads * sk * hd) as usize],
                    lse_s.clone(),
                    d_dot.clone(),
                ];
                self.check_spec_u32(
                    &ops::sparse_bwd(causal, def),
                    &env,
                    &[scale],
                    &bufs_bwd,
                    &u32_bwd,
                    5e-2,
                )?;
                if causal {
                    let mut slse_bf = ops::sparse_lse(true, def);
                    slse_bf.name = "sparse_lse_bf16";
                    for idx in [0usize, 1, 2, 5] {
                        slse_bf.bufs[idx].dtype = DType::Bf16;
                    }
                    self.check_spec_u32(&slse_bf, &env, &[scale], &bufs_lse, &u32_lse, 8e-2)?;
                    let mut sbwd_bf = ops::sparse_bwd(true, def);
                    sbwd_bf.name = "sparse_bwd_bf16";
                    for idx in [0usize, 1, 2, 3, 6, 7, 8] {
                        sbwd_bf.bufs[idx].dtype = DType::Bf16;
                    }
                    self.check_spec_u32(&sbwd_bf, &env, &[scale], &bufs_bwd, &u32_bwd, 8e-2)?;
                    let mut shbwd_bf = ops::sparse_hbwd(true, def);
                    shbwd_bf.name = "sparse_hbwd_bf16";
                    for idx in [0usize, 1, 2, 3, 6, 7, 8] {
                        shbwd_bf.bufs[idx].dtype = DType::Bf16;
                    }
                    let bufs_hbwd = vec![
                        q.clone(),
                        k.clone(),
                        v.clone(),
                        do_in.clone(),
                        vec![],
                        vec![],
                        vec![0.0; (heads * sq * hd) as usize],
                        vec![0.0; (heads * sk * hd) as usize],
                        vec![0.0; (heads * sk * hd) as usize],
                        lse_s.clone(),
                        d_dot.clone(),
                    ];
                    self.check_spec_u32(&shbwd_bf, &env, &[scale], &bufs_hbwd, &u32_bwd, 8e-2)?;
                    let mut gsum_bf = ops::gqa_sum();
                    gsum_bf.name = "gqa_sum_bf16";
                    for b in &mut gsum_bf.bufs {
                        b.dtype = DType::Bf16;
                    }
                    let gsum_env = [
                        ("outer", kv_heads),
                        ("reduce", heads / kv_heads),
                        ("inner", sk * hd),
                    ];
                    let gsum_bufs = vec![
                        fill_vec((heads * sk * hd) as usize, 981, 0.3),
                        fill_vec((heads * sk * hd) as usize, 982, 0.3),
                        vec![0.0; (kv_heads * sk * hd) as usize],
                        vec![0.0; (kv_heads * sk * hd) as usize],
                    ];
                    self.check_spec(&gsum_bf, &gsum_env, &[], &gsum_bufs, 3e-2)?;
                }
            }
        }

        // 4. `ops::flash_lse`, `ops::flash_dot`, and `ops::flash_pull` (F32 & BF16,
        //    causal & non-causal).
        {
            let (heads, kv_heads, sq, sk, hd) = (6u32, 2u32, 40u32, 56u32, 64u32);
            let q = fill_vec((heads * sq * hd) as usize, 971, 0.35);
            let k = fill_vec((kv_heads * sk * hd) as usize, 972, 0.35);
            let v = fill_vec((kv_heads * sk * hd) as usize, 973, 0.35);
            let do_in = fill_vec((heads * sq * hd) as usize, 974, 0.35);
            let scale = 1.0f32 / (hd as f32).sqrt();
            let dummy_sel = vec![0u32; sq as usize];
            let mut k_exp = Vec::with_capacity((heads * sk * hd) as usize);
            let mut v_exp = Vec::with_capacity((heads * sk * hd) as usize);
            for h in 0..heads as usize {
                let kvh = (h * kv_heads as usize) / heads as usize;
                let s0 = kvh * (sk * hd) as usize;
                let s1 = (kvh + 1) * (sk * hd) as usize;
                k_exp.extend_from_slice(&k[s0..s1]);
                v_exp.extend_from_slice(&v[s0..s1]);
            }
            let mut lse_true = Vec::new();
            let mut dot_true = Vec::new();
            for causal in [false, true] {
                let flse = ops::flash_lse(causal, def);
                self.check_spec(
                    &flse,
                    &[
                        ("heads", heads),
                        ("seq_q", sq),
                        ("seq_kv", sk),
                        ("head_dim", hd),
                    ],
                    &[scale],
                    &[
                        q.clone(),
                        k_exp.clone(),
                        v_exp.clone(),
                        vec![0.0; (heads * sq * hd) as usize],
                        vec![0.0; (heads * sq) as usize],
                    ],
                    5e-2,
                )?;
                let mut lse = vec![0.0f32; (heads * sq) as usize];
                let mut d_dot = vec![0.0f32; (heads * sq) as usize];
                let scale_log2 = f64::from(scale) * std::f64::consts::LOG2_E;
                for h in 0..heads as usize {
                    let kvh = (h * kv_heads as usize) / heads as usize;
                    for qi in 0..sq as usize {
                        let jlim = if causal {
                            let lim = qi as isize + sk as isize - sq as isize + 1;
                            if lim <= 0 {
                                0
                            } else {
                                (lim as usize).min(sk as usize)
                            }
                        } else {
                            sk as usize
                        };
                        let sc: Vec<f64> = (0..jlim)
                            .map(|j| {
                                (0..hd as usize)
                                    .map(|d| {
                                        f64::from(q[(h * sq as usize + qi) * hd as usize + d])
                                            * f64::from(
                                                k[(kvh * sk as usize + j) * hd as usize + d],
                                            )
                                    })
                                    .sum::<f64>()
                                    * scale_log2
                            })
                            .collect();
                        let mx = sc.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                        let l: f64 = if mx.is_finite() {
                            sc.iter().map(|s| (s - mx).exp2()).sum()
                        } else {
                            0.0
                        };
                        lse[h * sq as usize + qi] =
                            if l > 0.0 { (mx + l.log2()) as f32 } else { 0.0 };
                        let mut acc = vec![0.0f64; hd as usize];
                        if l > 0.0 {
                            for j in 0..jlim {
                                let p = (sc[j] - mx).exp2() / l;
                                for d in 0..hd as usize {
                                    acc[d] +=
                                        p * f64::from(v[(kvh * sk as usize + j) * hd as usize + d]);
                                }
                            }
                        }
                        d_dot[h * sq as usize + qi] = (0..hd as usize)
                            .map(|d| {
                                acc[d] * f64::from(do_in[(h * sq as usize + qi) * hd as usize + d])
                            })
                            .sum::<f64>()
                            as f32;
                    }
                }
                if causal {
                    lse_true = lse.clone();
                    dot_true = d_dot.clone();
                }
                self.check_spec(
                    &ops::flash_dot(),
                    &[("ht", heads * sq), ("hd", hd)],
                    &[],
                    &[q.clone(), do_in.clone(), vec![0.0; (heads * sq) as usize]],
                    1e-4,
                )?;
                let mut u32_fp = vec![vec![]; 10];
                u32_fp[4] = dummy_sel.clone();
                let fpull = ops::flash_pull(causal, def);
                self.check_spec_u32(
                    &fpull,
                    &[
                        ("heads", heads),
                        ("kv_heads", kv_heads),
                        ("seq_q", sq),
                        ("seq_kv", sk),
                        ("head_dim", hd),
                        ("block_size", 16),
                        ("sel_k", 1),
                    ],
                    &[scale],
                    &[
                        q.clone(),
                        k.clone(),
                        v.clone(),
                        do_in.clone(),
                        vec![],
                        vec![0.0; (heads * sq * hd) as usize],
                        vec![0.0; (kv_heads * sk * hd) as usize],
                        vec![0.0; (kv_heads * sk * hd) as usize],
                        lse,
                        d_dot,
                    ],
                    &u32_fp,
                    5e-2,
                )?;
            }
            // BF16 check for `flash_dot`, `flash_lse_causal` &
            // `flash_pull_causal` (exact training dtypes).
            let mut fdot_bf = ops::flash_dot();
            fdot_bf.bufs[0].dtype = DType::Bf16;
            fdot_bf.bufs[1].dtype = DType::Bf16;
            self.check_spec(
                &fdot_bf,
                &[("ht", heads * sq), ("hd", hd)],
                &[],
                &[q.clone(), do_in.clone(), vec![0.0; (heads * sq) as usize]],
                1e-2,
            )?;
            let mut fp_bf = ops::flash_pull(true, def);
            for idx in [0usize, 1, 2, 3, 5, 6, 7] {
                fp_bf.bufs[idx].dtype = DType::Bf16;
            }
            let mut flse_bf = ops::flash_lse(true, def);
            for idx in [0usize, 1, 2, 3] {
                flse_bf.bufs[idx].dtype = DType::Bf16;
            }
            self.check_spec(
                &flse_bf,
                &[
                    ("heads", heads),
                    ("seq_q", sq),
                    ("seq_kv", sk),
                    ("head_dim", hd),
                ],
                &[scale],
                &[
                    q.clone(),
                    k_exp,
                    v_exp,
                    vec![0.0; (heads * sq * hd) as usize],
                    vec![0.0; (heads * sq) as usize],
                ],
                8e-2,
            )?;
            let mut u32_fp = vec![vec![]; 10];
            u32_fp[4] = dummy_sel;
            self.check_spec_u32(
                &fp_bf,
                &[
                    ("heads", heads),
                    ("kv_heads", kv_heads),
                    ("seq_q", sq),
                    ("seq_kv", sk),
                    ("head_dim", hd),
                    ("block_size", 16),
                    ("sel_k", 1),
                ],
                &[scale],
                &[
                    q,
                    k,
                    v,
                    do_in,
                    vec![],
                    vec![0.0; (heads * sq * hd) as usize],
                    vec![0.0; (kv_heads * sk * hd) as usize],
                    vec![0.0; (kv_heads * sk * hd) as usize],
                    lse_true,
                    dot_true,
                ],
                &u32_fp,
                8e-2,
            )?;
        }
        Ok(())
    }

    fn check_arena(&self) -> CudaResult<()> {
        let spec = ops::axpby();
        let (m, n) = (32u32, 64u32);
        let env = [("m", m), ("n", n)];
        let scalars = [1.5f32, -0.5f32, 0.25f32];
        let elems = (m * n) as usize;
        let byte_len = elems * std::mem::size_of::<f32>();
        let bytes = byte_len as u64;
        let x = fill_vec(elems, 951, 1.0);
        let y = fill_vec(elems, 952, 1.0);
        let mut cpu_bufs = vec![x.clone(), y.clone(), vec![0.0f32; elems]];
        let cpu_u32 = vec![Vec::<u32>::new(); 3];
        cpu::eval_kernel(&spec, &env, &scalars, &mut cpu_bufs, &cpu_u32)?;

        let spans = [
            LiveSpan::new(0, bytes, 0, 1),
            LiveSpan::new(1, bytes, 0, 1),
            LiveSpan::new(2, bytes, 0, 1),
        ];
        let plan = ArenaPlan::solve_tlsf(&spans, ARENA_ALIGN);
        if !plan.verify_disjoint(&spans) {
            return Err("CudaArena plan failed disjointness check".into());
        }
        let arena = CudaArena::allocate(self.stream, plan)?;
        let px = arena.slot_ptr(0).ok_or("missing arena slot 0")?;
        let py = arena.slot_ptr(1).ok_or("missing arena slot 1")?;
        let pd = arena.slot_ptr(2).ok_or("missing arena slot 2")?;

        self.ctx.bind_to_thread().map_err(cuda_error)?;
        // SAFETY: `px` and `py` point to disjoint `byte_len`-byte slots inside
        // `arena`; `x` and `y` remain live through `self.stream.synchronize()`.
        unsafe {
            cuda_core::simt::memory::memcpy_htod_async(
                px,
                x.as_ptr(),
                byte_len,
                self.stream.cu_stream(),
            )
            .map_err(cuda_error)?;
            cuda_core::simt::memory::memcpy_htod_async(
                py,
                y.as_ptr(),
                byte_len,
                self.stream.cu_stream(),
            )
            .map_err(cuda_error)?;
        }

        let module = TileModule::from_spec(self.ctx.clone(), &spec, self.ver)?;
        let (regs, smem, local) = module.audit_func(spec.name)?;
        module.launch(self.stream, &spec, &env, &scalars, &[px, py, pd])?;

        let mut got = vec![0.0f32; elems];
        // SAFETY: `pd` points to a disjoint `byte_len`-byte slot in `arena`,
        // `got` has `elems` initialized f32 slots, and `synchronize()` finishes
        // before `got` is read.
        unsafe {
            cuda_core::simt::memory::memcpy_dtoh_async(
                got.as_mut_ptr(),
                pd,
                byte_len,
                self.stream.cu_stream(),
            )
            .map_err(cuda_error)?;
        }
        self.stream.synchronize().map_err(cuda_error)?;

        let err = max_diff(&got, &cpu_bufs[2], "arena/axpby")?;
        if err > 1e-4 {
            return Err(format!(
                "tile-parity arena/axpby failed: max_err={err:.3e} > 1e-4"
            ));
        }
        println!(
            "tile-parity {:22} regs={regs:3} smem={smem:6}B local={local}B max_err={err:.3e} ok",
            "arena/axpby"
        );
        Ok(())
    }
    fn check_belief(&mut self) -> CudaResult<()> {
        let (m, n) = (32u32, 64u32);
        let mn = (m * n) as usize;
        let g = fill_vec(mn, 1001, 1.0);
        let ema_g = fill_vec(mn, 1002, 0.5);
        self.check_spec(
            &belief::mona_blend("par_mona"),
            &[("m", m), ("n", n)],
            &[0.9],
            &[g.clone(), ema_g.clone()],
            1e-5,
        )?;
        let bw_a: Vec<f32> = fill_vec(mn, 1003, 0.5)
            .into_iter()
            .map(|v| v.abs() + 0.25)
            .collect();
        let bw_p: Vec<f32> = fill_vec(mn, 1004, 0.5)
            .into_iter()
            .map(|v| v.abs() + 0.25)
            .collect();
        let bw_g = fill_vec(mn, 1005, 0.2);
        self.check_spec(
            &belief::bw_prox("par_bw"),
            &[("m", m), ("n", n)],
            &[0.5, 0.05],
            &[bw_a, bw_p, bw_g],
            1e-4,
        )?;
        let mut r_ema = vec![1.0f32; m as usize];
        let mut c_ema = vec![1.0f32; n as usize];
        self.check_spec(
            &belief::mnd_rows("par_mnd_r"),
            &[("m", m), ("n", n)],
            &[0.9],
            &[
                g.clone(),
                ema_g.clone(),
                vec![0.0; m as usize],
                r_ema.clone(),
            ],
            1e-4,
        )?;
        self.check_spec(
            &belief::mnd_cols("par_mnd_c"),
            &[("n", n), ("m", m)],
            &[0.9],
            &[g.clone(), ema_g, vec![0.0; n as usize], c_ema.clone()],
            1e-4,
        )?;
        for (i, v) in r_ema.iter_mut().enumerate() {
            *v = 0.5 + (i as f32) * 0.1;
        }
        for (j, v) in c_ema.iter_mut().enumerate() {
            *v = 0.5 + (j as f32) * 0.05;
        }
        self.check_spec(
            &belief::mnd_scale("par_mnd_s"),
            &[("m", m), ("n", n)],
            &[1.0, 1.0, 1.0e-4],
            &[g.clone(), r_ema, c_ema],
            1e-4,
        )?;
        let y0 = fill_vec(mn, 1006, 2.0);
        let zs = fill_vec(mn, 1007, 1.5);
        for (kind, name) in [
            (belief::ProxKind::Sign, "par_prox_s"),
            (belief::ProxKind::Relu, "par_prox_r"),
            (belief::ProxKind::Clamp, "par_prox_c"),
        ] {
            self.check_spec(
                &belief::prox_step(kind, name),
                &[("m", m), ("n", n)],
                &[1.0, 2.0],
                &[y0.clone(), zs.clone(), vec![0.0; mn], vec![0.0; mn]],
                1e-5,
            )?;
        }
        self.check_spec(
            &belief::ctrl_guard("par_guard"),
            &[],
            &[0.5, 0.9, 1.5, 1.0],
            &[vec![20.0], vec![5.0], vec![0.0], vec![0.0], vec![1.0]],
            1e-6,
        )?;
        let red_max = KernelSpec {
            name: "par_rmax",
            dims: vec!["m", "n"],
            bufs: vec![
                baux_opt::semantics::ir::buf(
                    "x",
                    DType::F32,
                    baux_opt::semantics::ir::Shape::Mat(Dim::Sym("m"), Dim::Sym("n")),
                    Access::Read,
                ),
                baux_opt::semantics::ir::buf(
                    "out",
                    DType::F32,
                    baux_opt::semantics::ir::Shape::Vec(Dim::Sym("m")),
                    Access::Write,
                ),
            ],
            scalars: vec![],
            schedule: TileSchedule::default(),
            pattern: baux_opt::semantics::ir::Pattern::RowReduce {
                rows: Dim::Sym("m"),
                cols: Dim::Sym("n"),
                op: baux_opt::semantics::ir::ReduceOp::Max,
                map_in: baux_opt::semantics::ir::Expr::mat(0),
                out_buf: 1,
                post: vec![],
            },
        };
        let rmb = belief::lift_reduce(
            &red_max,
            0,
            belief::Order::Gh3,
            ["par_rm_fm", "par_rm_fv", "par_rm_nz", "par_rm_bw"],
        )?;
        let vx = vec![0.25f32; mn];
        self.check_spec(
            &rmb.fwd_mean,
            &[("m", m), ("n", n)],
            &[],
            &[g.clone(), vec![0.0; m as usize], vx.clone()],
            1e-4,
        )?;
        self.check_spec(
            &rmb.fwd_var,
            &[("m", m), ("n", n)],
            &[],
            &[g, vec![0.0; m as usize], vx],
            1e-4,
        )?;
        Ok(())
    }

    fn check_state(&mut self) -> CudaResult<()> {
        let shape = StepShape {
            seq: 32,
            dim: 32,
            hidden: 32,
            vocab: 32,
        };
        let sp = lower_boep(shape, 0.05, 0.1, 0.5, 0.0, 0.05, TileSchedule::default())?;
        let mut cpu_s = State::new(Cpu, sp.plan.clone(), &sp.specs, Vec::new())?;
        let target = Cuda::new(Arc::clone(self.ctx), Arc::clone(self.stream), self.ver);
        let mut cud_s = State::new(target, sp.plan, &sp.specs, Vec::new())?;
        let x = fill_vec((shape.seq * shape.dim) as usize, 1201, 0.5);
        let labels: Vec<u32> = (0..shape.seq).map(|i| (i * 7 + 3) % shape.vocab).collect();
        let nw = vec![1.0f32; shape.dim as usize];
        let w1 = fill_vec((shape.dim * shape.hidden) as usize, 1202, 0.2);
        let w2 = fill_vec((shape.hidden * shape.vocab) as usize, 1203, 0.2);
        let mut eye = vec![0.0f32; (shape.vocab * shape.vocab) as usize];
        for i in 0..shape.vocab as usize {
            eye[i * shape.vocab as usize + i] = 1.0;
        }
        cpu_s.write_f32(sp.slots.x, &x)?;
        cud_s.write_f32(sp.slots.x, &x)?;
        cpu_s.write_u32(sp.slots.labels, &labels)?;
        cud_s.write_u32(sp.slots.labels, &labels)?;
        cpu_s.write_f32(sp.slots.norm_w, &nw)?;
        cud_s.write_f32(sp.slots.norm_w, &nw)?;
        cpu_s.write_f32(sp.slots.w_in, &w1)?;
        cud_s.write_f32(sp.slots.w_in, &w1)?;
        cpu_s.write_f32(sp.slots.w_out, &w2)?;
        cud_s.write_f32(sp.slots.w_out, &w2)?;
        if let Some(wh) = sp.slots.whitener {
            cpu_s.write_f32(wh, &eye)?;
            cud_s.write_f32(wh, &eye)?;
        }
        for _ in 0..5 {
            cpu_s = cpu_s.run()?;
            cud_s = cud_s.run()?;
        }
        let cnll = cpu_s.read_f32(sp.slots.nll, shape.seq as usize)?;
        let gnll = cud_s.read_f32(sp.slots.nll, shape.seq as usize)?;
        let err = max_diff(&gnll, &cnll, "state/boep")?;
        if err > 1e-2 {
            return Err(format!("tile-parity state/boep failed: max_err={err:.3e}"));
        }
        self.passed += 1;
        println!(
            "tile-parity {:22} graph=true steps=5 max_err={err:.3e} ok",
            "state/boep"
        );
        Ok(())
    }

    fn check_krig(&mut self) -> CudaResult<()> {
        let shape = krig::KrigShape {
            queries: 16,
            k: 16,
            dim: 32,
        };
        let cfg = krig::KrigCfg {
            kernel: KrigKernel::Matern52,
            lengthscale: 2.0,
            nugget: 1.0e-3,
            lip: 1.5,
            spd_steps: 64,
            spd_tol: 1.0e-5,
        };
        let kp = krig::lower_krig(shape, cfg, TileSchedule::default())?;
        let (qidx, pi, pj) = krig::krig_indices(shape.queries, shape.k);
        let (qn, kn, dn) = (shape.queries as usize, shape.k as usize, shape.dim as usize);
        let mut xs = vec![0.0f32; qn * kn * dn];
        let mut qs = vec![0.0f32; qn * dn];
        let mut ys = vec![0.0f32; qn * kn];
        for q in 0..qn {
            for c_i in 0..dn {
                qs[q * dn + c_i] = ((q * 11 + c_i * 3) as f32 * 0.23).sin();
            }
            for i in 0..kn {
                let si = if q == 1 && i == 1 { 0 } else { i };
                for c_i in 0..dn {
                    xs[(q * kn + i) * dn + c_i] =
                        ((q * 17 + si * 7 + c_i * 5) as f32 * 0.37).cos() * 0.6;
                }
                ys[q * kn + i] = ((q * 13 + si * 5) as f32 * 0.41).sin() * 2.0;
            }
        }
        let mut cs = State::new(Cpu, kp.plan.clone(), &kp.specs, Vec::new())?;
        let target = Cuda::new(Arc::clone(self.ctx), Arc::clone(self.stream), self.ver);
        let mut gs = State::new(target, kp.plan, &kp.specs, Vec::new())?;
        cs.write_f32(kp.slots.xs, &xs)?;
        cs.write_f32(kp.slots.qs, &qs)?;
        cs.write_f32(kp.slots.ys, &ys)?;
        cs.write_u32(kp.slots.qidx, &qidx)?;
        cs.write_u32(kp.slots.pi, &pi)?;
        cs.write_u32(kp.slots.pj, &pj)?;
        gs.write_f32(kp.slots.xs, &xs)?;
        gs.write_f32(kp.slots.qs, &qs)?;
        gs.write_f32(kp.slots.ys, &ys)?;
        gs.write_u32(kp.slots.qidx, &qidx)?;
        gs.write_u32(kp.slots.pi, &pi)?;
        gs.write_u32(kp.slots.pj, &pj)?;
        cs = cs.run()?;
        gs = gs.run()?;
        let cm = cs.read_f32(kp.slots.mean, qn)?;
        let gm = gs.read_f32(kp.slots.mean, qn)?;
        let cv = cs.read_f32(kp.slots.var, qn)?;
        let gv = gs.read_f32(kp.slots.var, qn)?;
        let cc = cs.read_f32(kp.slots.cone, qn)?;
        let gc = gs.read_f32(kp.slots.cone, qn)?;
        let em = max_diff(&gm, &cm, "krig/mean")?;
        let ec = max_diff(&gc, &cc, "krig/cone")?;
        let mut rv = 0.0f32;
        for q in 0..qn {
            rv = rv.max((gv[q] - cv[q]).abs() / (1.0 + cv[q].abs()));
        }
        if em > 2.5e-2 || rv > 5.0e-2 || ec > 1.0e-3 {
            return Err(format!(
                "tile-parity state/krig failed: mean={em:.3e} var_rel={rv:.3e} cone={ec:.3e} cm={:?} gm={:?}",
                &cm[..4.min(qn)],
                &gm[..4.min(qn)],
            ));
        }
        // Pre-warmed H100 latency vs single-thread CPU LocalKrig (Q=256, k=16,
        // d=64).
        let bshape = krig::KrigShape {
            queries: 256,
            k: 16,
            dim: 64,
        };
        let bkp = krig::lower_krig(bshape, cfg, TileSchedule::default())?;
        let (bq, bpi, bpj) = krig::krig_indices(256, 16);
        let btarget = Cuda::new(Arc::clone(self.ctx), Arc::clone(self.stream), self.ver);
        let mut bgs = State::new(btarget, bkp.plan, &bkp.specs, Vec::new())?;
        bgs.write_f32(bkp.slots.xs, &vec![0.1f32; 256 * 16 * 64])?;
        bgs.write_f32(bkp.slots.qs, &vec![0.2f32; 256 * 64])?;
        bgs.write_f32(bkp.slots.ys, &vec![0.3f32; 256 * 16])?;
        bgs.write_u32(bkp.slots.qidx, &bq)?;
        bgs.write_u32(bkp.slots.pi, &bpi)?;
        bgs.write_u32(bkp.slots.pj, &bpj)?;
        bgs = bgs.run()?;
        let t0 = Instant::now();
        for _ in 0..20 {
            bgs = bgs.run()?;
        }
        let gpu_ms = t0.elapsed().as_secs_f64() * 1000.0 / 20.0;
        let x64 = vec![0.1f64; 16 * 64];
        let q64 = vec![0.2f64; 64];
        let y64 = vec![0.3f64; 16];
        let t1 = Instant::now();
        for _ in 0..256 {
            let lk = LocalKrig::fit_flat(&x64, 64, 16, &y64, cfg.kernel, 2.0, 1.0e-3)
                .map_err(String::from)?;
            std::hint::black_box(lk.predict_point(&x64, 64, &q64));
        }
        let cpu_ms = t1.elapsed().as_secs_f64() * 1000.0;
        self.passed += 1;
        println!(
            "tile-parity {:22} graph=true mean={em:.2e} var_rel={rv:.2e} cone={ec:.2e} q256_gpu={gpu_ms:.3}ms cpu={cpu_ms:.2}ms ok",
            "state/krig"
        );
        // Direct f64 LocalKrig::fit_flat parity across Matern52 + SquaredExp,
        // k=1, k=16, k=32 (MAX_K), all-duplicate neighbors, nugget=0.0,
        // lip=0.0.
        for (tag, kernel, k_val, nugget, lip, all_dup, tol_m, tol_v) in [
            (
                "krig/m52_k1",
                KrigKernel::Matern52,
                1u32,
                1.0e-3f32,
                0.0f32,
                false,
                1e-4f64,
                1e-4f64,
            ),
            (
                "krig/rbf_k16",
                KrigKernel::SquaredExp,
                16,
                1.0e-3,
                1.5,
                false,
                5e-3,
                1e-2,
            ),
            (
                "krig/m52_k32",
                KrigKernel::Matern52,
                32,
                1.0e-3,
                1.0,
                false,
                5e-3,
                1e-2,
            ),
            (
                "krig/rbf_k32",
                KrigKernel::SquaredExp,
                32,
                1.0e-3,
                0.0,
                false,
                1e-2,
                2e-2,
            ),
            (
                "krig/all_dup",
                KrigKernel::Matern52,
                16,
                1.0e-3,
                1.0,
                true,
                1e-3,
                5e-3,
            ),
            (
                "krig/nug0",
                KrigKernel::Matern52,
                8,
                0.0,
                0.0,
                false,
                5e-3,
                1e-2,
            ),
        ] {
            let eshape = krig::KrigShape {
                queries: 4,
                k: k_val,
                dim: 8,
            };
            let ecfg = krig::KrigCfg {
                kernel,
                lengthscale: 1.5,
                nugget,
                lip,
                spd_steps: 64,
                spd_tol: 1.0e-5,
            };
            let ekp = krig::lower_krig(eshape, ecfg, TileSchedule::default())?;
            let (eq, epi, epj) = krig::krig_indices(eshape.queries, eshape.k);
            let (eqn, ekn, edn) = (
                eshape.queries as usize,
                eshape.k as usize,
                eshape.dim as usize,
            );
            let mut exs = vec![0.0f32; eqn * ekn * edn];
            let mut eqs = vec![0.0f32; eqn * edn];
            let mut eys = vec![0.0f32; eqn * ekn];
            for q in 0..eqn {
                for c_i in 0..edn {
                    eqs[q * edn + c_i] = ((q * 11 + c_i * 3) as f32 * 0.31).sin();
                }
                for i in 0..ekn {
                    let si = if all_dup { 0 } else { i };
                    for c_i in 0..edn {
                        exs[(q * ekn + i) * edn + c_i] =
                            ((q * 17 + si * 7 + c_i * 5) as f32 * 0.43).cos() * 0.8;
                    }
                    eys[q * ekn + i] = ((q * 13 + i * 5) as f32 * 0.37).sin() * 1.5;
                }
            }
            let etarget = Cuda::new(Arc::clone(self.ctx), Arc::clone(self.stream), self.ver);
            let mut egs = State::new(etarget, ekp.plan, &ekp.specs, Vec::new())?;
            egs.write_f32(ekp.slots.xs, &exs)?;
            egs.write_f32(ekp.slots.qs, &eqs)?;
            egs.write_f32(ekp.slots.ys, &eys)?;
            egs.write_u32(ekp.slots.qidx, &eq)?;
            egs.write_u32(ekp.slots.pi, &epi)?;
            egs.write_u32(ekp.slots.pj, &epj)?;
            egs = egs.run()?;
            let gm = egs.read_f32(ekp.slots.mean, eqn)?;
            let gv = egs.read_f32(ekp.slots.var, eqn)?;
            let gs_v = egs.read_f32(ekp.slots.std, eqn)?;
            let gc = egs.read_f32(ekp.slots.cone, eqn)?;
            let mut max_m = 0.0f64;
            let mut max_vr = 0.0f64;
            let mut max_std = 0.0f64;
            let mut max_c = 0.0f64;
            for q in 0..eqn {
                if !gm[q].is_finite() || !gv[q].is_finite() || gv[q] < 0.0 || !gs_v[q].is_finite() {
                    return Err(format!(
                        "{tag} q={q}: invalid gpu output m={} v={} s={}",
                        gm[q], gv[q], gs_v[q]
                    ));
                }
                max_std = max_std.max((f64::from(gs_v[q]) - f64::from(gv[q]).sqrt()).abs());
                let x64: Vec<f64> = exs[q * ekn * edn..(q + 1) * ekn * edn]
                    .iter()
                    .map(|&v| f64::from(v))
                    .collect();
                let q64: Vec<f64> = eqs[q * edn..(q + 1) * edn]
                    .iter()
                    .map(|&v| f64::from(v))
                    .collect();
                let y64: Vec<f64> = eys[q * ekn..(q + 1) * ekn]
                    .iter()
                    .map(|&v| f64::from(v))
                    .collect();
                let lk = LocalKrig::fit_flat(
                    &x64,
                    edn,
                    ekn,
                    &y64,
                    kernel,
                    f64::from(ecfg.lengthscale),
                    f64::from(nugget),
                )
                .map_err(String::from)?;
                let pr = lk.predict_point(&x64, edn, &q64);
                max_m = max_m.max((f64::from(gm[q]) - pr.mean).abs());
                max_vr =
                    max_vr.max((f64::from(gv[q]) - pr.variance).abs() / (1.0 + pr.variance.abs()));
                let mut want_c = f64::NEG_INFINITY;
                for i in 0..ekn {
                    let mut d2 = 0.0f64;
                    for c_i in 0..edn {
                        let df = x64[i * edn + c_i] - q64[c_i];
                        d2 += df * df;
                    }
                    want_c = want_c.max(y64[i] - f64::from(lip) * d2.sqrt());
                }
                max_c = max_c.max((f64::from(gc[q]) - want_c).abs());
            }
            if max_m > tol_m || max_vr > tol_v || max_std > 1e-5 || max_c > 1e-4 {
                return Err(format!(
                    "tile-parity {tag} vs f64 failed: mean={max_m:.3e} var_rel={max_vr:.3e} std={max_std:.3e} cone={max_c:.3e}"
                ));
            }
            self.passed += 1;
            println!(
                "tile-parity {tag:22} vs_f64 mean={max_m:.2e} var_rel={max_vr:.2e} std={max_std:.2e} cone={max_c:.2e} ok"
            );
        }
        Ok(())
    }

    fn check_train(&mut self) -> CudaResult<()> {
        let g = GraphSpec::dense_transformer(32, 2, 4, 2, 64, 48);
        let seq = 32u32;
        let tokens: Vec<u32> = (0..seq).map(|i| (i * 5 + 1) % 48).collect();
        let labels: Vec<u32> = (0..seq).map(|i| (i * 5 + 2) % 48).collect();
        for (label, mode, pull, mona, lr) in [
            (
                "state/mnd_polar",
                OptMode::MndPolar,
                PullMode::Expect,
                Some(0.8),
                0.04,
            ),
            (
                "state/mnd_diag",
                OptMode::MndDiag,
                PullMode::Expect,
                None,
                0.025,
            ),
            (
                "state/polar_kacz",
                OptMode::Polar,
                PullMode::Kacz,
                None,
                0.04,
            ),
            (
                "state/kron_polar",
                OptMode::KronPolar,
                PullMode::Expect,
                None,
                0.04,
            ),
            (
                "state/kron_diag",
                OptMode::KronDiag,
                PullMode::Expect,
                None,
                0.025,
            ),
        ] {
            let mut cfg = TrainCfg::for_seq(seq, mode);
            cfg.pull = pull;
            cfg.mona_beta = mona;
            cfg.kacz_rows = 16;
            cfg.kacz_iters = 2;
            cfg.kron_rank = 16;
            let tp = lower_train(&g, cfg, TileSchedule::default())?;
            let mut cs = State::new(Cpu, tp.plan.clone(), &tp.specs, Vec::new())?;
            let target = Cuda::new(Arc::clone(self.ctx), Arc::clone(self.stream), self.ver);
            let mut gs = State::new(target, tp.plan.clone(), &tp.specs, Vec::new())?;
            tp.init_state(&mut cs, 42, 0.0, 0.0)?;
            tp.init_state(&mut gs, 42, 0.0, 0.0)?;
            tp.write_batch(&mut cs, &tokens, &labels)?;
            tp.write_batch(&mut gs, &tokens, &labels)?;
            for w in 0..2u64 {
                tp.rotate_kacz(&mut cs, w)?;
                tp.rotate_kacz(&mut gs, w)?;
                cs = cs.run()?;
                gs = gs.run()?;
            }
            let g0: f32 =
                gs.read_f32(tp.slots.nll, seq as usize)?.iter().sum::<f32>() / (seq as f32);
            tp.set_lr(&mut cs, lr, 0.12, 1.0)?;
            tp.set_lr(&mut gs, lr, 0.12, 1.0)?;
            let mut max_rel = 0.0f32;
            let mut g_end = g0;
            for s in 0..6u64 {
                tp.rotate_kacz(&mut cs, s + 2)?;
                tp.rotate_kacz(&mut gs, s + 2)?;
                cs = cs.run()?;
                gs = gs.run()?;
                let cl: f32 =
                    cs.read_f32(tp.slots.nll, seq as usize)?.iter().sum::<f32>() / (seq as f32);
                let gl: f32 =
                    gs.read_f32(tp.slots.nll, seq as usize)?.iter().sum::<f32>() / (seq as f32);
                if !gl.is_finite() {
                    return Err(format!("{label} step {s} non-finite loss {gl}"));
                }
                max_rel = max_rel.max((cl - gl).abs() / (1.0 + cl.abs()));
                g_end = gl;
            }
            if max_rel > 8.0e-2 || g_end >= g0 - 0.1 {
                return Err(format!(
                    "tile-parity {label} failed: g0={g0:.4} g_end={g_end:.4} max_rel={max_rel:.3e}"
                ));
            }
            self.passed += 1;
            println!(
                "tile-parity {label:22} graph=true {g0:.4}->{g_end:.4} max_rel={max_rel:.2e} ok"
            );
        }
        // Verify pre-commit ctrl_guard spike skip keeps weights AND all
        // persistent optimizer/dual states bit-identical inside CudaGraph,
        // and verify forward-only `eval_loss` mutates zero persistent state.
        let mut gcfg = TrainCfg::for_seq(seq, OptMode::MndDiag);
        gcfg.mona_beta = Some(0.8);
        gcfg.kacz_rows = 16;
        gcfg.kacz_iters = 1;
        gcfg.guard_spike = 1.05;
        let tp = lower_train(&g, gcfg, TileSchedule::default())?;
        let target = Cuda::new(Arc::clone(self.ctx), Arc::clone(self.stream), self.ver);
        let mut gs = State::new(target, tp.plan.clone(), &tp.specs, Vec::new())?;
        tp.init_state(&mut gs, 99, 0.05, 0.1)?;
        tp.write_batch(&mut gs, &tokens, &labels)?;
        gs.write_f32(tp.slots.g_ema, &[0.5])?;
        gs.write_f32(tp.slots.g_acc, &[1.0])?;
        let wl = tp.slots.linears[0];
        let wlen = (wl.in_dim * wl.out_dim) as usize;
        let wb = gs.read_f32(wl.w, wlen)?;
        let mom_b = gs.read_f32(wl.mom, wlen)?;
        let kz_b = gs.read_f32(wl.kacz, wlen)?;
        let rv_b = gs.read_f32(wl.row_v.unwrap(), wl.in_dim as usize)?;
        let cv_b = gs.read_f32(wl.col_v.unwrap(), wl.out_dim as usize)?;
        let mn_b = gs.read_f32(wl.mona.unwrap(), wlen)?;
        let em_b = gs.read_f32(tp.slots.emb_mom, (tp.vocab * tp.width) as usize)?;
        let ep_b = gs.read_f32(tp.slots.emb_prec, tp.width as usize)?;
        gs = gs.run()?;
        let wa = gs.read_f32(wl.w, wlen)?;
        let mom_a = gs.read_f32(wl.mom, wlen)?;
        let kz_a = gs.read_f32(wl.kacz, wlen)?;
        let rv_a = gs.read_f32(wl.row_v.unwrap(), wl.in_dim as usize)?;
        let cv_a = gs.read_f32(wl.col_v.unwrap(), wl.out_dim as usize)?;
        let mn_a = gs.read_f32(wl.mona.unwrap(), wlen)?;
        let em_a = gs.read_f32(tp.slots.emb_mom, (tp.vocab * tp.width) as usize)?;
        let ep_a = gs.read_f32(tp.slots.emb_prec, tp.width as usize)?;
        let sc = gs.read_f32(tp.slots.g_scale, 1)?[0];
        let bk = gs.read_f32(tp.slots.g_bk, 1)?[0];
        if sc != 0.0
            || bk != 1.0
            || wb != wa
            || mom_b != mom_a
            || kz_b != kz_a
            || rv_b != rv_a
            || cv_b != cv_a
            || mn_b != mn_a
            || em_b != em_a
            || ep_b != ep_a
        {
            return Err(format!(
                "tile-parity state/guard failed: scale={sc} bk={bk} w={} mom={} kz={} rv={} cv={} mona={} em={} ep={}",
                wb == wa,
                mom_b == mom_a,
                kz_b == kz_a,
                rv_b == rv_a,
                cv_b == cv_a,
                mn_b == mn_a,
                em_b == em_a,
                ep_b == ep_a
            ));
        }
        // Verify eval_loss mutates zero persistent state (including
        // g_ema/g_bk/g_acc).
        let ema_b = gs.read_f32(tp.slots.g_ema, 1)?;
        let bk_b = gs.read_f32(tp.slots.g_bk, 1)?;
        let acc_b = gs.read_f32(tp.slots.g_acc, 1)?;
        let val_tok: Vec<u32> = (0..seq).map(|i| (i * 11 + 7) % 48).collect();
        let val_lbl: Vec<u32> = (0..seq).map(|i| (i * 11 + 8) % 48).collect();
        let (gs_e, eval_l) = tp.eval_loss(gs, &val_tok, &val_lbl)?;
        gs = gs_e;
        if !eval_l.is_finite()
            || gs.read_f32(tp.slots.g_ema, 1)? != ema_b
            || gs.read_f32(tp.slots.g_bk, 1)? != bk_b
            || gs.read_f32(tp.slots.g_acc, 1)? != acc_b
            || gs.read_f32(wl.w, wlen)? != wa
            || gs.read_f32(wl.mom, wlen)? != mom_a
            || gs.read_f32(wl.kacz, wlen)? != kz_a
            || gs.read_f32(wl.row_v.unwrap(), wl.in_dim as usize)? != rv_a
            || gs.read_f32(tp.slots.emb_prec, tp.width as usize)? != ep_a
        {
            return Err(format!(
                "tile-parity state/eval_loss mutated persistent state (loss={eval_l})"
            ));
        }
        self.passed += 1;
        println!(
            "tile-parity {:22} graph=true scale=0 bk=1 exact_skip=true eval_pure=true ok",
            "state/guard"
        );
        for dt in [None, gcfg.gemm_dtype] {
            let ep = lower_eval(&g, seq, TileSchedule::default(), dt)?;
            let et = Cuda::new(Arc::clone(self.ctx), Arc::clone(self.stream), self.ver);
            let mut es = State::new(et, ep.plan.clone(), &ep.specs, Vec::new())?;
            ep.sync_train(&mut es, &tp, &gs)?;
            let (_, flash_l) = ep.eval_loss(es, &val_tok, &val_lbl)?;
            if (eval_l - flash_l).abs() >= 5.0e-3 {
                return Err(format!(
                    "tile-parity state/flash_eval dt={dt:?} mismatch: train={eval_l:.6} flash={flash_l:.6}"
                ));
            }
        }
        self.passed += 1;
        println!("tile-parity {:22} graph=true flash_eval=ok", "state/flash");
        Ok(())
    }

    fn check_prox(&mut self) -> CudaResult<()> {
        let shape = ProxShape {
            seq: 32,
            dim: 16,
            hidden: 32,
            layers: 2,
            vocab: 4,
        };
        let cfg = ProxCfg {
            kind: belief::ProxKind::Sign,
            mode: OptMode::MndPolar,
            pull: PullMode::Kacz,
            gamma: 1.0,
            gamma_p: 4.0,
            tgt_step: 2.5,
            kacz_rows: 16,
            kacz_iters: 2,
            ridge: 0.02,
            ..ProxCfg::default()
        };
        let pp = lower_prox(shape, cfg, TileSchedule::default())?;
        let target = Cuda::new(Arc::clone(self.ctx), Arc::clone(self.stream), self.ver);
        let mut gs = State::new(target, pp.plan.clone(), &pp.specs, Vec::new())?;
        pp.init_state(&mut gs, 7, 0.015)?;
        let mut x = vec![0.0f32; 32 * 16];
        let mut labels = vec![0u32; 32];
        for i in 0..32 {
            let cls = (i % 4) as u32;
            labels[i] = cls;
            for c_i in 0..16 {
                let sig = if c_i / 4 == cls as usize { 1.0 } else { -0.5 };
                x[i * 16 + c_i] = sig + 0.1 * ((i * 11 + c_i * 3) as f32).sin();
            }
        }
        gs.write_f32(pp.slots.x, &x)?;
        gs.write_u32(pp.slots.labels, &labels)?;
        let w0_pre = gs.read_f32(pp.slots.hidden[0].w, 16 * 32)?;
        gs = gs.run()?;
        let l0: f32 = gs.read_f32(pp.slots.nll, 32)?.iter().sum::<f32>() / 32.0;
        for _ in 0..20 {
            gs = gs.run()?;
        }
        let l1: f32 = gs.read_f32(pp.slots.nll, 32)?.iter().sum::<f32>() / 32.0;
        let w0_post = gs.read_f32(pp.slots.hidden[0].w, 16 * 32)?;
        let max_dw = w0_pre
            .iter()
            .zip(w0_post.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        if max_dw <= 1.0e-2 || !l1.is_finite() || l1 >= l0 - 0.15 {
            return Err(format!(
                "tile-parity state/prox_sign failed: {l0:.4}->{l1:.4} max_dw={max_dw:.4}"
            ));
        }
        self.passed += 1;
        println!(
            "tile-parity {:22} graph=true {l0:.4}->{l1:.4} max_dw={max_dw:.4} ok",
            "state/prox_sign"
        );
        Ok(())
    }
}

fn manifest_bpt(corpus: &Path) -> Option<f64> {
    let raw = std::fs::read_to_string(corpus.join("manifest.json")).ok()?;
    let key = "\"bytes_per_token\"";
    let pos = raw.find(key)?;
    let rest = raw[pos + key.len()..].trim_start();
    let rest = rest.strip_prefix(':')?.trim_start();
    let end = rest
        .find(|ch: char| {
            !ch.is_ascii_digit() && ch != '.' && ch != 'e' && ch != 'E' && ch != '-' && ch != '+'
        })
        .unwrap_or(rest.len());
    let val = rest[..end].parse::<f64>().ok()?;
    (val.is_finite() && val > 0.0).then_some(val)
}

fn shuffle_u32(src: &[u32], seed: u64) -> Vec<u32> {
    let mut out = src.to_vec();
    let mut s = seed ^ 0x9e37_79b9_7f4a_7c15;
    for i in (1..out.len()).rev() {
        s = s.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = s;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        let j = ((z ^ (z >> 31)) as usize) % (i + 1);
        out.swap(i, j);
    }
    out
}

/// Live single-source `State<Cuda>` (`CompiledPlan` + `CudaGraph`) Transformer
/// pretraining runner over real `.bauxptn` corpora (`baux-cuda ir-train`).
pub fn run_ir_train(args: &[String]) -> CudaResult<()> {
    let mut corpus = PathBuf::from("/corpora/slowrun_gpt2_100m");
    let mut mode_str = String::from("mnd-polar");
    let mut pull_str = String::from("expect");
    let mut dtype_str = String::from("bf16");
    let mut layers = 12u32;
    let mut width = 768u32;
    let mut heads = 12u32;
    let mut kv_heads = 12u32;
    let mut ff = 2048u32;
    let mut vocab = 50_304u32;
    let mut seq = 1024u32;
    let mut rounds = 64u32;
    let mut cold = 48u32;
    let mut kacz_iters = 0u32;
    let mut kacz_vel = 0.0f32;
    let mut kron_rank = 32u32;
    let mut polar_steps = 5u32;
    let mut metric_gs = false;
    let mut tied_cap = 0.0f32;
    let mut ada_ns = false;
    let mut lr = 0.0015f32;
    let mut elr = 0.0005f32;
    let mut ridge = 1.0e-4f32;
    let mut decay = 0.01f32;
    let mut bm = 128u32;
    let mut bn = 128u32;
    let mut bk = 64u32;
    let mut swizzle = 2u32;
    let mut latency = 4u32;
    let mut mona = 0.0f32;
    let mut deflate = true;
    let mut use_graph = true;
    let mut flash_eval = false;
    let mut profile_steps = false;
    let mut seed = 42u64;
    let mut bpt = 0.0f64;
    let mut val_interval = 32u32;

    let mut i = 0usize;
    while i < args.len() {
        let flag = args[i].as_str();
        let next = |idx: &mut usize| -> CudaResult<&str> {
            *idx += 1;
            args.get(*idx)
                .map(String::as_str)
                .ok_or_else(|| format!("missing value for {flag}"))
        };
        match flag {
            "--corpus" => corpus = PathBuf::from(next(&mut i)?),
            "--mode" => mode_str = next(&mut i)?.to_owned(),
            "--pull" => pull_str = next(&mut i)?.to_owned(),
            "--dtype" => dtype_str = next(&mut i)?.to_owned(),
            "--layers" => layers = next(&mut i)?.parse().map_err(|e| format!("{flag}: {e}"))?,
            "--width" => width = next(&mut i)?.parse().map_err(|e| format!("{flag}: {e}"))?,
            "--heads" => heads = next(&mut i)?.parse().map_err(|e| format!("{flag}: {e}"))?,
            "--kv-heads" => kv_heads = next(&mut i)?.parse().map_err(|e| format!("{flag}: {e}"))?,
            "--ff" => ff = next(&mut i)?.parse().map_err(|e| format!("{flag}: {e}"))?,
            "--vocab" => vocab = next(&mut i)?.parse().map_err(|e| format!("{flag}: {e}"))?,
            "--seq" => seq = next(&mut i)?.parse().map_err(|e| format!("{flag}: {e}"))?,
            "--rounds" => rounds = next(&mut i)?.parse().map_err(|e| format!("{flag}: {e}"))?,
            "--cold" => cold = next(&mut i)?.parse().map_err(|e| format!("{flag}: {e}"))?,
            "--kacz-iters" => {
                kacz_iters = next(&mut i)?.parse().map_err(|e| format!("{flag}: {e}"))?;
            }
            "--kacz-vel" => {
                kacz_vel = next(&mut i)?.parse().map_err(|e| format!("{flag}: {e}"))?;
            }
            "--kron-rank" => {
                kron_rank = next(&mut i)?.parse().map_err(|e| format!("{flag}: {e}"))?;
            }
            "--polar-steps" => {
                polar_steps = next(&mut i)?.parse().map_err(|e| format!("{flag}: {e}"))?;
            }
            "--metric-gs" => metric_gs = true,
            "--tied-cap" => {
                tied_cap = next(&mut i)?.parse().map_err(|e| format!("{flag}: {e}"))?;
            }
            "--ada-ns" => ada_ns = true,
            "--lr" => lr = next(&mut i)?.parse().map_err(|e| format!("{flag}: {e}"))?,
            "--elr" => elr = next(&mut i)?.parse().map_err(|e| format!("{flag}: {e}"))?,
            "--ridge" => ridge = next(&mut i)?.parse().map_err(|e| format!("{flag}: {e}"))?,
            "--decay" => decay = next(&mut i)?.parse().map_err(|e| format!("{flag}: {e}"))?,
            "--mona" => mona = next(&mut i)?.parse().map_err(|e| format!("{flag}: {e}"))?,
            "--seed" => seed = next(&mut i)?.parse().map_err(|e| format!("{flag}: {e}"))?,
            "--bpt" => bpt = next(&mut i)?.parse().map_err(|e| format!("{flag}: {e}"))?,
            "--bm" => bm = next(&mut i)?.parse().map_err(|e| format!("{flag}: {e}"))?,
            "--bn" => bn = next(&mut i)?.parse().map_err(|e| format!("{flag}: {e}"))?,
            "--bk" => bk = next(&mut i)?.parse().map_err(|e| format!("{flag}: {e}"))?,
            "--swizzle" => swizzle = next(&mut i)?.parse().map_err(|e| format!("{flag}: {e}"))?,
            "--latency" => latency = next(&mut i)?.parse().map_err(|e| format!("{flag}: {e}"))?,
            "--val-interval" => {
                val_interval = next(&mut i)?.parse().map_err(|e| format!("{flag}: {e}"))?;
            }
            "--no-graph" => use_graph = false,
            "--no-deflate" => deflate = false,
            "--flash-eval" => flash_eval = true,
            "--profile-steps" => profile_steps = true,
            other => return Err(format!("unknown ir-train flag {other:?}")),
        }
        i += 1;
    }

    let mode = match mode_str.as_str() {
        "mnd-polar" => OptMode::MndPolar,
        "mnd-diag" => OptMode::MndDiag,
        "polar" => OptMode::Polar,
        "polya" => OptMode::Polya,
        "kron-polar" => OptMode::KronPolar,
        "kron-diag" => OptMode::KronDiag,
        "newton-polar" | "newton_polar" => OptMode::NewtonPolar,
        "rmt-polar" | "rmt_polar" => OptMode::RmtPolar,
        other => return Err(format!("unknown --mode {other:?}")),
    };
    let pull = match pull_str.as_str() {
        "expect" => PullMode::Expect,
        "kacz" => PullMode::Kacz,
        other => return Err(format!("unknown --pull {other:?}")),
    };
    let gemm_dtype = match dtype_str.as_str() {
        "bf16" => Some(DType::Bf16),
        "f16" => Some(DType::F16),
        "f32" | "fp32" => None,
        other => return Err(format!("unknown --dtype {other:?}")),
    };
    if bpt <= 0.0 {
        bpt = manifest_bpt(&corpus).unwrap_or(4.30);
    }

    let ctx = CudaContext::new(0).map_err(cuda_error)?;
    let dev = ctx.device_name().map_err(cuda_error)?;
    let (maj, min, sm) = device_sm(&ctx)?;
    let avail = probe_tileiras().ok_or("tileiras not found")?;
    let ver = pick_version(maj, min, &avail)
        .ok_or_else(|| format!("no compatible Tile IR version for sm_{sm}"))?;
    let stream = ctx.new_stream().map_err(cuda_error)?;
    let e_ctx = Arc::clone(&ctx);
    let e_stream = Arc::clone(&stream);

    let graph = GraphSpec::dense_transformer(width, layers, heads, kv_heads, ff, vocab);
    let mut cfg = TrainCfg::for_seq(seq, mode);
    cfg.pull = pull;
    cfg.kacz_rows = 32;
    cfg.kacz_iters = kacz_iters;
    cfg.kacz_vel = kacz_vel;
    cfg.kron_rank = kron_rank;
    cfg.polar_steps = polar_steps;
    cfg.metric_gs = metric_gs;
    cfg.tied_cap = tied_cap;
    cfg.ada_ns = ada_ns;
    cfg.gemm_dtype = gemm_dtype;
    cfg.ridge = ridge;
    cfg.decay = decay;
    cfg.deflate = deflate;
    cfg.mona_beta = (mona > 0.0).then_some(mona);

    let gsched = TileSchedule {
        bm,
        bn,
        bk,
        swizzle_log: swizzle,
        load_latency: latency,
        ..TileSchedule::default()
    };
    let t_build = Instant::now();
    let tp = lower_train(&graph, cfg, gsched)?;
    let target = Cuda::new(ctx, stream, ver).with_graph(use_graph);
    let mut st = State::new(target, tp.plan.clone(), &tp.specs, Vec::new())?;
    tp.init_state(&mut st, seed, 0.0, 0.0)?;
    let build_ms = t_build.elapsed().as_secs_f64() * 1000.0;

    println!(
        "ir-train: dev={dev} sm_{sm} ver={} graph={use_graph} mode={mode_str} pull={pull_str} dtype={dtype_str} kron_rank={kron_rank} polar_steps={polar_steps} metric_gs={metric_gs} kacz_iters={kacz_iters} kacz_vel={kacz_vel:.3} ridge={ridge} flash_eval={flash_eval} deflate={deflate} mona={mona:.2} L={layers} D={width} H={heads}/{kv_heads} FF={ff} V={vocab} params={:.2}M T={seq} rounds={rounds} cold={cold} lr={lr} elr={elr} wd={decay} seed={seed} bpt={bpt:.4} specs={} steps={} persist={:.1}MB scratch={:.1}MB compile={build_ms:.0}ms",
        ver.tag(),
        f64::from(graph.total_params) / 1.0e6,
        tp.specs.len(),
        tp.plan.steps.len(),
        tp.plan.persistent_bytes as f64 / (1024.0 * 1024.0),
        tp.plan.scratch_bytes() as f64 / (1024.0 * 1024.0),
    );

    let train_set = crate::artifact::pretrain::CorpusSet::load(&corpus.join("train.bauxptn"))?;
    let val_set = crate::artifact::pretrain::CorpusSet::load(&corpus.join("validation.bauxptn"))?;
    let mut val_wins = Vec::with_capacity(4);
    for w in 0..4u32 {
        val_wins.push(val_set.causal_batch(seq as usize, seed, w)?.batch);
    }
    let shuf_tok = shuffle_u32(&val_wins[0].tokens, seed.wrapping_add(1));

    let eval_fn = |state: State<Cuda>,
                   tok: &[u32],
                   lbl: &[u32]|
     -> CudaResult<(State<Cuda>, f64)> { tp.eval_loss(state, tok, lbl) };

    // Cold-start Kaczmarz duals with lr = 0 on real corpus tokens (strict
    // 0-W^T).
    tp.set_lr(&mut st, 0.0, 0.0, 0.0)?;
    for w in 0..cold {
        let b = train_set.causal_batch(seq as usize, seed, w)?.batch;
        tp.write_batch(&mut st, &b.tokens, &b.labels)?;
        tp.rotate_kacz(&mut st, u64::from(w))?;
        st = st.run()?;
    }
    st.write_f32(tp.slots.g_ema, &[0.0])?;
    st.write_f32(tp.slots.g_bk, &[0.0])?;
    st.write_f32(tp.slots.g_acc, &[0.0])?;

    let sched = LrSchedule::Wsd {
        warmup_frac: 0.05,
        decay_frac: 0.20,
    };
    let mut step_ms = Vec::with_capacity(rounds as usize);
    let mut last_train = 0.0f64;
    for r in 0..rounds {
        let eta = schedule_eta(sched, r, rounds);
        let b = train_set.causal_batch(seq as usize, seed, r + cold)?.batch;
        let t0 = Instant::now();
        tp.set_lr(&mut st, lr * eta, elr * eta, r as f32)?;
        tp.write_batch(&mut st, &b.tokens, &b.labels)?;
        tp.rotate_kacz(&mut st, u64::from(r + cold))?;
        st = st.run()?;
        let dt = t0.elapsed().as_secs_f64() * 1000.0;
        if r >= 2 {
            step_ms.push(dt);
        }
        let mid_val = val_interval > 0 && (r + 1) % val_interval == 0 && r + 1 < rounds;
        let need_log = r == 0 || r + 1 == rounds || mid_val;
        if need_log {
            let nll = st.read_f32(tp.slots.nll, seq as usize)?;
            last_train = nll.iter().map(|&v| f64::from(v)).sum::<f64>() / (seq as f64);
            let bk = st.read_f32(tp.slots.g_bk, 1)?[0];
            if mid_val {
                let mut vs = 0.0f64;
                for wb in &val_wins {
                    let (ns, vl) = eval_fn(st, &wb.tokens, &wb.labels)?;
                    st = ns;
                    vs += vl;
                }
                let mv4 = vs / (val_wins.len() as f64);
                println!(
                    "ir-train r={:4}/{rounds} eta={eta:.3} train={last_train:.4} val4={mv4:.4} bpb={:.4} bk={bk:.0} dt={dt:.2}ms",
                    r + 1,
                    to_bpb(mv4, bpt),
                );
            } else {
                println!(
                    "ir-train r={:4}/{rounds} eta={eta:.3} train={last_train:.4} bpb={:.4} bk={bk:.0} dt={dt:.2}ms",
                    r + 1,
                    to_bpb(last_train, bpt),
                );
            }
        }
    }

    let (ep_opt, mut est_opt) = if flash_eval {
        let ep = lower_eval(&graph, seq, gsched, gemm_dtype)?;
        let et = Cuda::new(e_ctx, e_stream, ver).with_graph(use_graph);
        let es = State::new(et, ep.plan.clone(), &ep.specs, Vec::new())?;
        (Some(ep), Some(es))
    } else {
        (None, None)
    };
    if let (Some(ep), Some(es)) = (&ep_opt, est_opt.as_mut()) {
        ep.sync_train(es, &tp, &st)?;
    }

    let mut vsum = 0.0f64;
    let mut val0 = 0.0f64;
    for (wi, wb) in val_wins.iter().enumerate() {
        let vl = if let (Some(ep), Some(es)) = (&ep_opt, est_opt.take()) {
            let (ns, l) = ep.eval_loss(es, &wb.tokens, &wb.labels)?;
            est_opt = Some(ns);
            l
        } else {
            let (ns, l) = eval_fn(st, &wb.tokens, &wb.labels)?;
            st = ns;
            l
        };
        if wi == 0 {
            val0 = vl;
        }
        vsum += vl;
    }
    let val4 = vsum / (val_wins.len() as f64);
    let shuf_val = if let (Some(ep), Some(es)) = (&ep_opt, est_opt.take()) {
        let (ns, l) = ep.eval_loss(es, &shuf_tok, &val_wins[0].labels)?;
        est_opt = Some(ns);
        let _ = est_opt;
        l
    } else {
        let (ns, l) = eval_fn(st, &shuf_tok, &val_wins[0].labels)?;
        st = ns;
        l
    };
    if profile_steps {
        let resolved = st.target().resolve_exec(
            st.plan(),
            st.persistent_map(),
            st.arena(),
            st.persistent(),
            st.kernels(),
        )?;
        let mut by_name: std::collections::BTreeMap<&'static str, (usize, f64)> =
            std::collections::BTreeMap::new();
        let mut total_ms = 0.0f64;
        let mut fwd_ms = 0.0f64;
        for (idx, (step, cstep)) in st.plan().steps.iter().zip(&resolved).enumerate() {
            let (
                PlanOp::Kernel {
                    name,
                    dims,
                    scalars,
                    ..
                },
                CudaStep::Kernel {
                    spec_idx: si,
                    ptrs: row,
                },
            ) = (&step.op, cstep)
            else {
                continue;
            };
            let kernel = &st.kernels()[*si];
            let (Some(module), Some(func)) = (&kernel.module, kernel.func) else {
                continue;
            };
            let ts = Instant::now();
            module.launch_func(func, st.target().stream(), &kernel.spec, dims, scalars, row)?;
            st.target().stream().synchronize().map_err(cuda_error)?;
            let dt = ts.elapsed().as_secs_f64() * 1000.0;
            total_ms += dt;
            if idx < tp.eval_steps {
                fwd_ms += dt;
            }
            let entry = by_name.entry(*name).or_insert((0, 0.0));
            entry.0 += 1;
            entry.1 += dt;
        }
        let mut rows_p: Vec<(&'static str, usize, f64)> =
            by_name.into_iter().map(|(k, (c, ms))| (k, c, ms)).collect();
        rows_p.sort_by(|a, b| b.2.total_cmp(&a.2));
        println!(
            "ir-train PROFILE total_sync_ms={total_ms:.2} fwd_ms={fwd_ms:.2} ({:.1}%) bwd_opt_ms={:.2} ({:.1}%)",
            100.0 * fwd_ms / total_ms.max(1e-6),
            total_ms - fwd_ms,
            100.0 * (total_ms - fwd_ms) / total_ms.max(1e-6),
        );
        for (name, cnt, ms) in rows_p {
            println!(
                "  profile {:18} calls={cnt:4} ms={ms:7.2} ({:5.1}%)",
                name,
                100.0 * ms / total_ms.max(1e-6),
            );
        }
    }
    let ctx_gain = shuf_val - val0;
    let bk = st.read_f32(tp.slots.g_bk, 1)?[0];
    step_ms.sort_by(f64::total_cmp);
    let med_ms = if step_ms.is_empty() {
        0.0
    } else {
        step_ms[step_ms.len() / 2]
    };
    let mean_ms = if step_ms.is_empty() {
        0.0
    } else {
        step_ms.iter().sum::<f64>() / (step_ms.len() as f64)
    };
    let toks = if med_ms > 0.0 {
        f64::from(seq) / (med_ms / 1000.0)
    } else {
        0.0
    };
    println!(
        "ir-train DONE mode={mode_str} pull={pull_str} graph={use_graph} tokens={} train={last_train:.4} val0={val0:.4} val4={val4:.4} bpb4={:.4} shuf={shuf_val:.4} ctx_gain={ctx_gain:+.4} bk={bk:.0} med_ms={med_ms:.2} mean_ms={mean_ms:.2} tok_s={toks:.0}",
        u64::from(rounds) * u64::from(seq),
        to_bpb(val4, bpt),
    );
    Ok(())
}

/// Live NVIDIA GPU numerical parity suite for pure-Rust binary `.tileir` ->
/// `tileiras` `.cubin` kernels vs `baux_opt::semantics::ir::cpu::eval_kernel`
/// (`baux-cuda tile-parity`).
pub fn run_parity(args: &[String]) -> CudaResult<()> {
    let only_topk = args.iter().any(|a| a == "topk");
    let only_segment = args.iter().any(|a| a == "segment");
    let only_scan = args.iter().any(|a| a == "scan");
    let only_diff = args.iter().any(|a| a == "diff");
    let only_knn = args.iter().any(|a| a == "knn");
    let ctx = CudaContext::new(0).map_err(cuda_error)?;
    let dev = ctx.device_name().map_err(cuda_error)?;
    let (maj, min, sm) = device_sm(&ctx)?;
    let bin = find_tileiras();
    let avail = probe_tileiras().ok_or_else(|| {
        format!(
            "tileiras not found at {} (requires CUDA 13.2/13.3+)",
            bin.display()
        )
    })?;
    let ver = pick_version(maj, min, &avail)
        .ok_or_else(|| format!("no compatible Tile IR version for sm_{sm}"))?;
    println!(
        "tile-parity: device={dev} sm_{sm} ver={} tileiras={}",
        ver.tag(),
        bin.display()
    );
    let stream = ctx.new_stream().map_err(cuda_error)?;
    let mut runner = ParityCtx {
        ctx: &ctx,
        stream: &stream,
        ver,
        passed: 0,
    };
    if only_topk || only_segment || only_scan || only_diff || only_knn {
        if only_topk {
            runner.check_topk()?;
            println!("tile-parity topk: {} passed", runner.passed);
        }
        if only_segment {
            let before = runner.passed;
            runner.check_segment()?;
            println!("tile-parity segment: {} passed", runner.passed - before);
        }
        if only_scan {
            let before = runner.passed;
            runner.check_scan()?;
            println!("tile-parity scan: {} passed", runner.passed - before);
        }
        if only_diff {
            let before = runner.passed;
            runner.check_diff()?;
            println!("tile-parity diff: {} passed", runner.passed - before);
        }
        if only_knn {
            let before = runner.passed;
            runner.check_knn()?;
            println!("tile-parity knn: {} passed", runner.passed - before);
        }
        return Ok(());
    }
    runner.check_maps()?;
    runner.check_reduces()?;
    runner.check_topk()?;
    runner.check_segment()?;
    runner.check_scan()?;
    runner.check_diff()?;
    runner.check_knn()?;
    runner.check_gemms()?;
    runner.check_attns()?;
    runner.check_sparse()?;
    runner.check_belief()?;
    runner.check_arena()?;
    runner.check_state()?;
    runner.check_train()?;
    let mut errs = Vec::new();
    if let Err(e) = runner.check_prox() {
        println!("ERROR: {e}");
        errs.push(e);
    }
    if let Err(e) = runner.check_krig() {
        println!("ERROR: {e}");
        errs.push(e);
    }
    if !errs.is_empty() {
        return Err(errs.join(" | "));
    }
    println!(
        "tile-parity: ALL {} KERNELS + ARENA PASS (0 B spills, pure Rust Tile IR)",
        runner.passed
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_list() {
        let out = "13.1\n13.2\n13.3.0\n 13.4 \n13.2.0\nbad\n";
        assert_eq!(
            parse_versions(out),
            vec![
                TileIrVersion::V13_2,
                TileIrVersion::V13_3,
                TileIrVersion::V13_4,
            ]
        );
        assert!(parse_versions("").is_empty());
        assert!(parse_versions("13.1\n12.9\n").is_empty());
    }

    #[test]
    fn version_pick() {
        let all = [
            TileIrVersion::V13_3,
            TileIrVersion::V13_2,
            TileIrVersion::V13_4,
        ];
        assert_eq!(pick_version(7, 5, &all), None);
        assert_eq!(pick_version(8, 0, &all), Some(TileIrVersion::V13_4));
        assert_eq!(pick_version(9, 0, &[TileIrVersion::V13_2]), None);
        assert_eq!(
            pick_version(9, 0, &[TileIrVersion::V13_2, TileIrVersion::V13_3]),
            Some(TileIrVersion::V13_3)
        );
        assert_eq!(
            pick_version(10, 0, &[TileIrVersion::V13_2]),
            Some(TileIrVersion::V13_2)
        );
    }

    #[test]
    fn arena_lanes() {
        let spans = [
            LiveSpan::new(0, 1024, 0, 1),
            LiveSpan::new(1, 512, 2, 3),
            LiveSpan::copy(2, 2048, 0, 1),
            LiveSpan::collective(3, 4096, 0, 1),
        ];
        let plan = ArenaPlan::solve_tlsf(&spans, ARENA_ALIGN);
        assert!(plan.verify_disjoint(&spans));
        let (copy_base, coll_base, total) = lane_layout(&plan);
        assert_eq!(copy_base, 1024);
        assert_eq!(coll_base, 1024 + 2048);
        assert_eq!(total, 1024 + 2048 + 4096);
        assert_eq!(
            plan_offset(&plan, copy_base, coll_base, total, 0),
            Some((0, 1024))
        );
        assert_eq!(
            plan_offset(&plan, copy_base, coll_base, total, 1),
            Some((0, 512))
        );
        assert_eq!(
            plan_offset(&plan, copy_base, coll_base, total, 2),
            Some((copy_base, 2048))
        );
        assert_eq!(
            plan_offset(&plan, copy_base, coll_base, total, 3),
            Some((coll_base, 4096))
        );
        assert_eq!(plan_offset(&plan, copy_base, coll_base, total, 99), None);

        let empty = ArenaPlan::solve_tlsf(&[], ARENA_ALIGN);
        let (_, _, min_total) = lane_layout(&empty);
        assert_eq!(min_total, ARENA_ALIGN);
    }

    #[test]
    fn missing_tool() {
        let missing = unique_temp().with_extension("missing_bin");
        assert!(probe_path(&missing).is_none());
        let err = assemble_with(&missing, &[1, 2, 3, 4], 90).unwrap_err();
        assert!(err.contains("failed to launch"));
        assert!(assemble_with(&missing, &[], 90).is_err());
        assert!(assemble_with(&missing, &[1], 75).is_err());
    }
}
