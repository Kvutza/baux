use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{SystemTime, UNIX_EPOCH};

use ::tileir::tileir::{TileIrVersion, supports_tileir};
use sha2::{Digest, Sha256};

use crate::capture::CudaResult;

const ENV_TILEIRAS: &str = "CUTILE_TILEIRAS_PATH";
const ENV_TOOLKIT: &str = "CUDA_TOOLKIT_PATH";
const ENV_CUDAHOME: &str = "CUDA_HOME";
const ENV_CACHE: &str = "TILEIR_CACHE_DIR";
const DEFAULT_BIN: &str = "/usr/local/cuda/bin/tileiras";
pub(super) const ELF_MAGIC: [u8; 4] = *b"\x7fELF";
const MAX_WORKERS: usize = 16;

type CubinKey = (u32, [u8; 32]);

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);
static CUBIN_MEM: OnceLock<Mutex<HashMap<CubinKey, Arc<[u8]>>>> = OnceLock::new();
static TOOL_TAG: OnceLock<String> = OnceLock::new();

fn cubin_mem() -> &'static Mutex<HashMap<CubinKey, Arc<[u8]>>> {
    CUBIN_MEM.get_or_init(|| Mutex::new(HashMap::new()))
}

pub(super) fn cache_dir() -> Option<PathBuf> {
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

fn run_misses(
    bin: &Path,
    dir: Option<&Path>,
    miss_keys: &[(CubinKey, &[u8])],
) -> Vec<CudaResult<Arc<[u8]>>> {
    let misses = miss_keys.len();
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
        let res = assemble_with(bin, code, key.0).map(|cubin| store_cached(dir, key, cubin));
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
    slots
        .into_iter()
        .map(|m| {
            m.into_inner()
                .ok()
                .flatten()
                .unwrap_or_else(|| Err(String::from("missing assembled cubin slot")))
        })
        .collect()
}

pub(super) fn assemble_batch(items: &[(u32, &[u8])]) -> (Vec<CudaResult<Arc<[u8]>>>, usize, usize) {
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
        let assembled = run_misses(&bin, dir.as_deref(), &miss_keys);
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_list() {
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
    fn test_version() {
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
    fn test_missing() {
        let missing = unique_temp().with_extension("missing_bin");
        assert!(probe_path(&missing).is_none());
        let err = assemble_with(&missing, &[1, 2, 3, 4], 90).unwrap_err();
        assert!(err.contains("failed to launch"));
        assert!(assemble_with(&missing, &[], 90).is_err());
        assert!(assemble_with(&missing, &[1], 75).is_err());
    }
}
