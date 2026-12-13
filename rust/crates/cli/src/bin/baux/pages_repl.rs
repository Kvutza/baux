//! Verified Pyodide WASM staging, deterministic `baux_py.zip` builder,
//! and unified Rust security audit runner replacing legacy Python scripts.

mod repl_audit;
mod repl_zip;

pub use repl_audit::{AuditConfig, NetMode, security_audit};

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use baux::artifact::blake3::sha256_hex;
use baux::artifact::json::{self, Map, Value, json};
use repl_zip::{WASM_ARCNAME, pyzip_bytes};

const LOCAL_MARKERS: [&str; 2] = ["/Users/", "/home/runner/"];
const PYODIDE_PREFIX: &str = "https://cdn.jsdelivr.net/pyodide/";
const WASM_FILENAME: &str = "baux_rust.cpython-312-wasm32-emscripten.so";

const PINS_JSON: &str = include_str!("pins.json");

struct ManifestEntry {
    name: String,
    size: u64,
    sha256: String,
}

struct PyodidePin {
    version: String,
    url: String,
    files: Vec<ManifestEntry>,
}

fn pyodide_pin() -> Result<PyodidePin, String> {
    let root: Value = json::from_str(PINS_JSON).map_err(|e| format!("parse pins.json: {e}"))?;
    let pyo = &root["pyodide"];
    let version = pyo["version"]
        .as_str()
        .ok_or("missing pyodide.version in pins.json")?
        .to_string();
    let url = pyo["url"]
        .as_str()
        .ok_or("missing pyodide.url in pins.json")?
        .to_string();
    let seq = pyo["files"]
        .as_seq()
        .ok_or("missing pyodide.files in pins.json")?;
    let mut files = Vec::with_capacity(seq.len());
    for item in seq {
        files.push(ManifestEntry {
            name: item["name"]
                .as_str()
                .ok_or("missing pyodide file name")?
                .to_string(),
            size: item["size"].as_u64().ok_or("missing pyodide file size")?,
            sha256: item["sha256"]
                .as_str()
                .ok_or("missing pyodide file sha256")?
                .to_string(),
        });
    }
    Ok(PyodidePin {
        version,
        url,
        files,
    })
}

const THEME_SCRIPTS: [(&str, &str); 3] = [
    ("repl_worker_js", "repl_worker.js"),
    ("webgpu_bridge_js", "webgpu_bridge.js"),
    ("webgpu_worker_js", "webgpu_worker.js"),
];

fn check_noleak(label: &str, payload: &[u8]) -> Result<(), String> {
    for marker in LOCAL_MARKERS {
        if payload
            .windows(marker.len())
            .any(|window| window == marker.as_bytes())
        {
            return Err(format!("Host path marker '{marker}' leaked into {label}"));
        }
    }
    Ok(())
}

fn walk_files(root: &Path, out: &mut Vec<PathBuf>) -> Result<(), String> {
    if !root.is_dir() {
        return Ok(());
    }
    for entry in fs::read_dir(root).map_err(|e| format!("read_dir {}: {e}", root.display()))? {
        let entry = entry.map_err(|e| e.to_string())?;
        let path = entry.path();
        if path.is_dir() {
            walk_files(&path, out)?;
        } else {
            out.push(path);
        }
    }
    Ok(())
}

fn find_wasmso(root: &Path, explicit: Option<&Path>) -> Result<PathBuf, String> {
    let verify = |cand: &Path, origin: &str| -> Result<PathBuf, String> {
        let resolved = if cand.is_absolute() {
            cand.to_path_buf()
        } else {
            root.join(cand)
        };
        if resolved.is_file() {
            Ok(resolved)
        } else {
            Err(format!(
                "WASM extension specified via {origin} not found: {}",
                cand.display()
            ))
        }
    };

    if let Some(p) = explicit {
        return verify(p, "--wasm-so");
    }
    if let Ok(env_val) = std::env::var("BAUX_WASM_SO")
        && !env_val.trim().is_empty()
    {
        return verify(Path::new(env_val.trim()), "BAUX_WASM_SO");
    }

    let direct_candidates = [
        root.join(".cache/baux/wasm").join(WASM_FILENAME),
        root.join("rust/target/wasm32-unknown-emscripten/release")
            .join(WASM_FILENAME),
        root.join("rust/target/wasm32-unknown-emscripten/release/libbaux_rust.so"),
    ];
    for cand in direct_candidates {
        if cand.is_file() {
            return Ok(cand);
        }
    }

    let buck_out = root.join("buck-out");
    if buck_out.is_dir() {
        let mut all = Vec::new();
        walk_files(&buck_out, &mut all)?;
        all.sort();
        if let Some(exact) = all
            .iter()
            .find(|p| p.file_name().and_then(|n| n.to_str()) == Some(WASM_FILENAME))
        {
            return Ok(exact.clone());
        }
        if let Some(target_so) = all.iter().find(|p| {
            p.extension().and_then(|e| e.to_str()) == Some("so")
                && p.to_string_lossy().contains("baux-py-wasm")
        }) {
            return Ok(target_so.clone());
        }
    }

    Err(format!(
        "Missing compiled {WASM_FILENAME}. Pass --wasm-so PATH, set BAUX_WASM_SO, \
         or build //:baux-py-wasm into buck-out or .cache/baux/wasm/."
    ))
}

fn download_verified(
    url: &str,
    dst: &Path,
    expected_size: u64,
    expected_sha256: &str,
) -> Result<(), String> {
    if !url.starts_with(PYODIDE_PREFIX) {
        return Err(format!("Refusing non-allowlisted Pyodide URL: {url}"));
    }
    if let Some(parent) = dst.parent() {
        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let tmp = dst.with_extension(format!(
        "{}.tmp",
        dst.extension().and_then(|e| e.to_str()).unwrap_or("bin")
    ));
    let status = Command::new("curl")
        .args([
            "--fail",
            "--location",
            "--silent",
            "--show-error",
            "--proto",
            "=https",
            "--tlsv1.2",
            "--max-time",
            "120",
            "-A",
            "baux-pages-builder/1.0",
            "-o",
            &tmp.display().to_string(),
            url,
        ])
        .status()
        .map_err(|e| format!("run curl {url}: {e}"))?;
    if !status.success() {
        let _ = fs::remove_file(&tmp);
        return Err(format!("curl failed fetching {url} (exit {status})"));
    }
    let bytes = fs::read(&tmp).map_err(|e| format!("read {}: {e}", tmp.display()))?;
    let actual_size = bytes.len() as u64;
    let actual_sha = sha256_hex(&bytes);
    if actual_size != expected_size || actual_sha != expected_sha256 {
        let _ = fs::remove_file(&tmp);
        return Err(format!(
            "Verification failed for {}: size {} != {} or sha256 {} != {}",
            dst.display(),
            actual_size,
            expected_size,
            actual_sha,
            expected_sha256
        ));
    }
    fs::rename(&tmp, dst).map_err(|e| format!("rename {} -> {}: {e}", tmp.display(), dst.display()))
}

fn stage_pyodide(
    pin: &PyodidePin,
    cache_dir: &Path,
    offline: bool,
) -> Result<Vec<(String, PathBuf)>, String> {
    let mut resolved = Vec::with_capacity(pin.files.len());
    for entry in &pin.files {
        if entry.name.contains('/') || entry.name.contains('\\') || entry.name.contains("..") {
            return Err(format!(
                "Unsafe filename in Pyodide manifest: {}",
                entry.name
            ));
        }
        let target = cache_dir.join(&entry.name);
        let mut valid_cached = false;
        if target.is_file() {
            let bytes = fs::read(&target).map_err(|e| format!("read {}: {e}", target.display()))?;
            if bytes.len() as u64 == entry.size && sha256_hex(&bytes) == entry.sha256 {
                valid_cached = true;
            }
        }
        if !valid_cached {
            if offline {
                return Err(format!(
                    "Missing or invalid cached Pyodide file {} in --offline mode",
                    target.display()
                ));
            }
            let url = format!("{}{}", pin.url, entry.name);
            download_verified(&url, &target, entry.size, &entry.sha256)?;
        }
        resolved.push((entry.name.clone(), target));
    }
    Ok(resolved)
}

fn trim_lockfile(lock_path: &Path, allowed_roots: &[&str]) -> Result<Vec<u8>, String> {
    let raw =
        fs::read_to_string(lock_path).map_err(|e| format!("read {}: {e}", lock_path.display()))?;
    let data: Value =
        json::from_str(&raw).map_err(|e| format!("parse {}: {e}", lock_path.display()))?;
    let all_pkgs = data["packages"]
        .as_map()
        .ok_or_else(|| format!("{} missing 'packages' map", lock_path.display()))?;

    let mut keep = BTreeSet::new();
    let mut stack: Vec<String> = allowed_roots.iter().map(|s| (*s).to_string()).collect();
    while let Some(pkg) = stack.pop() {
        if keep.contains(&pkg) {
            continue;
        }
        let Some(pkg_val) = all_pkgs.get(pkg.as_str()) else {
            continue;
        };
        keep.insert(pkg);
        if let Some(deps) = pkg_val["depends"].as_seq() {
            for dep in deps {
                if let Some(dep_name) = dep.as_str() {
                    stack.push(dep_name.to_string());
                }
            }
        }
    }

    let mut trimmed_pkgs = Map::new();
    for pkg_name in keep {
        if let Some(pkg_val) = all_pkgs.get(pkg_name.as_str()) {
            trimmed_pkgs.insert(pkg_name, pkg_val.clone());
        }
    }
    let mut root_obj = Map::new();
    root_obj.insert("info", data["info"].clone());
    root_obj.insert("packages", Value::from(trimmed_pkgs));
    json::to_vec(&Value::from(root_obj)).map_err(|e| e.to_string())
}

fn stage_scripts(root: &Path, assets_dirs: &[PathBuf]) -> Result<Value, String> {
    let mut companion_entries = Map::new();
    let theme_dir = root.join("forest/theme");

    for (manifest_key, filename) in THEME_SCRIPTS {
        let src = theme_dir.join(filename);
        if !src.is_file() {
            continue;
        }
        let blob = fs::read(&src).map_err(|e| format!("read {}: {e}", src.display()))?;
        check_noleak(filename, &blob)?;
        for assets_dir in assets_dirs {
            let dst = assets_dir.join(filename);
            let _ = fs::remove_file(&dst);
            fs::write(&dst, &blob).map_err(|e| format!("write {}: {e}", dst.display()))?;
        }
        companion_entries.insert(
            manifest_key,
            json!({
                "path": filename,
                "sha256": sha256_hex(&blob),
                "size": blob.len() as u64,
            }),
        );
    }

    let oxcaml_candidates = [
        root.join("admin/ui/_build/default/oxcaml_eval.js"),
        theme_dir.join("oxcaml_eval.js"),
    ];
    let oxcaml_src = oxcaml_candidates.into_iter().find(|p| p.is_file());
    if let Some(src) = oxcaml_src {
        let blob = fs::read(&src).map_err(|e| format!("read {}: {e}", src.display()))?;
        check_noleak("oxcaml_eval.js", &blob)?;
        for assets_dir in assets_dirs {
            let dst = assets_dir.join("oxcaml_eval.js");
            let _ = fs::remove_file(&dst);
            fs::write(&dst, &blob).map_err(|e| format!("write {}: {e}", dst.display()))?;
        }
        companion_entries.insert(
            "oxcaml_eval_js",
            json!({
                "path": "oxcaml_eval.js",
                "sha256": sha256_hex(&blob),
                "size": blob.len() as u64,
            }),
        );
    } else if !assets_dirs.is_empty()
        && assets_dirs
            .iter()
            .all(|d| d.join("oxcaml_eval.js").is_file())
    {
        let blob = fs::read(assets_dirs[0].join("oxcaml_eval.js")).map_err(|e| e.to_string())?;
        check_noleak("oxcaml_eval.js", &blob)?;
        companion_entries.insert(
            "oxcaml_eval_js",
            json!({
                "path": "oxcaml_eval.js",
                "sha256": sha256_hex(&blob),
                "size": blob.len() as u64,
            }),
        );
    }

    Ok(Value::from(companion_entries))
}

pub struct ReplStageConfig<'a> {
    pub wasm_so: Option<&'a Path>,
    pub assets_dirs: &'a [PathBuf],
    pub cache_dir: Option<&'a Path>,
    pub offline: bool,
    pub zip_only: bool,
}

/// Stage verified Pyodide WASM assets, `baux_py.zip`, companion JS scripts, and
/// `repl_manifest.json`.
pub fn stage_repl(root: &Path, cfg: &ReplStageConfig<'_>) -> Result<Value, String> {
    if cfg.assets_dirs.is_empty() {
        return Err("at least one --assets-dir is required".into());
    }
    let so_path = find_wasmso(root, cfg.wasm_so)?;
    let so_payload = fs::read(&so_path).map_err(|e| format!("read {}: {e}", so_path.display()))?;
    if so_payload.is_empty() {
        return Err(format!(
            "WASM extension file is empty: {}",
            so_path.display()
        ));
    }
    check_noleak(WASM_ARCNAME, &so_payload)?;

    let zip_bytes = pyzip_bytes(root, &so_payload)?;
    let zip_sha = sha256_hex(&zip_bytes);

    let pyo = pyodide_pin()?;
    let default_cache = root
        .join(".cache/baux/pyodide")
        .join(format!("v{}", pyo.version));
    let cache_dir = cfg.cache_dir.unwrap_or(&default_cache);

    let mut pyodide_entries = Map::new();
    let mut staged_pyodide_blobs = BTreeMap::new();
    if !cfg.zip_only {
        for (name, src_path) in stage_pyodide(&pyo, cache_dir, cfg.offline)? {
            let blob = if name == "pyodide-lock.json" {
                trim_lockfile(&src_path, &["numpy"])?
            } else {
                fs::read(&src_path).map_err(|e| format!("read {}: {e}", src_path.display()))?
            };
            if name.ends_with(".js") || name.ends_with(".json") {
                check_noleak(&name, &blob)?;
            }
            pyodide_entries.insert(
                name.clone(),
                json!({
                    "sha256": sha256_hex(&blob),
                    "size": blob.len() as u64,
                }),
            );
            staged_pyodide_blobs.insert(name, blob);
        }
    }

    for assets_dir in cfg.assets_dirs {
        fs::create_dir_all(assets_dir)
            .map_err(|e| format!("mkdir {}: {e}", assets_dir.display()))?;
        let zip_dst = assets_dir.join("baux_py.zip");
        let _ = fs::remove_file(&zip_dst);
        fs::write(&zip_dst, &zip_bytes).map_err(|e| format!("write {}: {e}", zip_dst.display()))?;
        if !cfg.zip_only {
            let pyo_dir = assets_dir.join("pyodide");
            fs::create_dir_all(&pyo_dir)
                .map_err(|e| format!("mkdir {}: {e}", pyo_dir.display()))?;
            for (name, blob) in &staged_pyodide_blobs {
                let dst = pyo_dir.join(name);
                let _ = fs::remove_file(&dst);
                fs::write(&dst, blob).map_err(|e| format!("write {}: {e}", dst.display()))?;
            }
        }
    }

    let companion_entries = stage_scripts(root, cfg.assets_dirs)?;
    let repl_manifest = json!({
        "baux_py_zip": {
            "path": "baux_py.zip",
            "sha256": zip_sha,
            "size": zip_bytes.len() as u64,
        },
        "companion_files": companion_entries,
        "pyodide_files": Value::from(pyodide_entries),
        "pyodide_version": pyo.version,
        "schema_version": 1_u64,
        "wasm_extension": {
            "path": WASM_ARCNAME,
            "sha256": sha256_hex(&so_payload),
            "size": so_payload.len() as u64,
        },
    });
    let mut manifest_text = json::pretty_string(&repl_manifest).map_err(|e| e.to_string())?;
    manifest_text.push('\n');

    for assets_dir in cfg.assets_dirs {
        let dst = assets_dir.join("repl_manifest.json");
        let _ = fs::remove_file(&dst);
        fs::write(&dst, manifest_text.as_bytes())
            .map_err(|e| format!("write {}: {e}", dst.display()))?;
    }

    Ok(repl_manifest)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn lockfile_trimmed() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("clock")
            .as_nanos();
        let lock_path = std::env::temp_dir().join(format!("baux-lock-{nanos}.json"));
        fs::write(
            &lock_path,
            r#"{"info":{"arch":"wasm32"},"packages":{"numpy":{"depends":["openblas"]},"openblas":{"depends":[]},"pandas":{"depends":["numpy"]}}}"#,
        )
        .unwrap();
        let out = trim_lockfile(&lock_path, &["numpy"]).expect("trim");
        let _ = fs::remove_file(&lock_path);
        let s = String::from_utf8(out).unwrap();
        assert!(s.contains("\"numpy\""));
        assert!(s.contains("\"openblas\""));
        assert!(!s.contains("\"pandas\""));
    }
}
