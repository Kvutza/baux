//! Imperative filesystem checkpoint I/O over linear `baux::train::ExecArena`
//! and pure `baux::train::codec` verification.

use std::path::{Path, PathBuf};

use baux_autotune::train::{ExecArena, codec};

pub(super) fn write_ckpt<A: ExecArena>(arena: &A, path: &Path) -> Result<(), String> {
    if let Some(dir) = path.parent()
        && !dir.as_os_str().is_empty()
    {
        std::fs::create_dir_all(dir).map_err(|e| format!("mkdir {}: {e}", dir.display()))?;
    }
    let encoded = arena.export_bytes()?;
    let tmp = path.with_extension(format!("tmp.{}.safetensors", std::process::id()));
    std::fs::write(&tmp, &encoded).map_err(|e| format!("write {}: {e}", tmp.display()))?;
    std::fs::rename(&tmp, path).map_err(|e| format!("rename {}: {e}", path.display()))
}

/// Expands a `{round}` placeholder so periodic saves keep every snapshot.
pub(super) fn round_path(path: &Path, round: u32) -> PathBuf {
    let text = path.to_string_lossy();
    if text.contains("{round}") {
        PathBuf::from(text.replace("{round}", &round.to_string()))
    } else {
        path.to_path_buf()
    }
}

pub(super) fn read_ckpt<A: ExecArena>(arena: A, path: &Path) -> Result<A, (A, String)> {
    let raw = match std::fs::read(path) {
        Ok(b) => b,
        Err(e) => return Err((arena, format!("read {}: {e}", path.display()))),
    };
    arena.import_bytes(&raw)
}

/// Writes one step into a checkpoint store root
/// (`<root>/<step>/checkpoint.safetensors` + `manifest.json`).
pub(super) fn write_store<A: ExecArena>(
    arena: &A,
    root: &Path,
    step: u32,
    keep: u32,
) -> Result<(), String> {
    let components = vec![baux::checkpoint::Component {
        name: String::from("arena"),
        blob: arena.export_bytes()?,
        tensors: arena.inventory(),
    }];
    baux::checkpoint::save_step(root, step, &components, keep)
}

pub(super) fn check_manifest(root: &Path, step: u32, name: &str, raw: &[u8]) -> Result<(), String> {
    let manifest_path = root.join(step.to_string()).join("manifest.json");
    let text = std::fs::read_to_string(&manifest_path)
        .map_err(|e| format!("read {}: {e}", manifest_path.display()))?;
    codec::check_manifest(&text, step, name, raw)
}

pub(super) fn read_store<A: ExecArena>(
    arena: A,
    root: &Path,
    step: Option<u32>,
) -> Result<(A, u32), (A, String)> {
    let step = match step {
        Some(s) => s,
        None => match baux::checkpoint::latest(root) {
            Ok(Some(s)) => s,
            Ok(None) => {
                return Err((arena, format!("no checkpoints under {}", root.display())));
            }
            Err(e) => return Err((arena, e)),
        },
    };
    let raw = match baux::checkpoint::load_component(root, step, "arena") {
        Ok(b) => b,
        Err(e) => return Err((arena, e)),
    };
    if let Err(e) = check_manifest(root, step, "arena", &raw)
        .and_then(|()| codec::check_inventory(&arena.inventory(), &raw, step))
    {
        return Err((arena, e));
    }
    let arena = arena.import_bytes(&raw)?;
    Ok((arena, step))
}
