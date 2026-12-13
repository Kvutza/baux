//! Parallel workspace scanner and embedded asset digester.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

use rayon::prelude::*;

use super::parse::parse_source;
use super::types::{CrateSpec, FileSnap};

/// Derive a file's default module path relative to its crate `src/` directory.
pub fn file_modpath(src_root: &Path, file: &Path) -> String {
    let Ok(rel) = file.strip_prefix(src_root) else {
        return String::new();
    };
    let mut parts: Vec<String> = rel
        .components()
        .map(|c| c.as_os_str().to_string_lossy().to_string())
        .collect();
    if let Some(last) = parts.last_mut() {
        *last = last.trim_end_matches(".rs").to_owned();
    }
    if parts
        .last()
        .is_some_and(|s| s == "lib" || s == "main" || s == "mod")
    {
        parts.pop();
    }
    parts.join("::")
}

fn collect_rs(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_rs(&path, out);
        } else if path.extension().is_some_and(|e| e == "rs") {
            out.push(path);
        }
    }
}

fn file_meta(path: &Path) -> Option<(u64, u64)> {
    let meta = fs::metadata(path).ok()?;
    let mtime = meta
        .modified()
        .ok()?
        .duration_since(UNIX_EPOCH)
        .ok()?
        .as_nanos() as u64;
    Some((mtime, meta.len()))
}

/// Scan selected workspace crates in parallel. Files are always read and
/// re-parsed so timestamp-preserving edits cannot reuse stale snapshots.
pub fn scan_crates(
    root: &Path,
    specs: &[&CrateSpec],
    _prev: &BTreeMap<String, FileSnap>,
) -> BTreeMap<String, FileSnap> {
    let mut work = Vec::new();
    for spec in specs {
        let src_dir = root.join(spec.src_dir);
        let mut files = Vec::new();
        collect_rs(&src_dir, &mut files);
        for path in files {
            work.push((*spec, src_dir.clone(), path));
        }
    }
    let snaps: Vec<FileSnap> = work
        .into_par_iter()
        .filter_map(|(spec, src_dir, path)| {
            let rel = path
                .strip_prefix(root)
                .ok()?
                .to_string_lossy()
                .replace('\\', "/");
            let (mtime_ns, byte_len) = file_meta(&path)?;
            let src = fs::read_to_string(&path).ok()?;
            let mod_prefix = file_modpath(&src_dir, &path);
            let mut snap = parse_source(&src, &rel, spec.name, &mod_prefix, &path);
            snap.mtime_ns = mtime_ns;
            snap.byte_len = byte_len;
            Some(snap)
        })
        .collect();
    snaps.into_iter().map(|s| (s.rel_path.clone(), s)).collect()
}
