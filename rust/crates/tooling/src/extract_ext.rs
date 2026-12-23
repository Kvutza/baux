use std::collections::BTreeMap;
use std::fs;
use std::os::unix::fs::symlink;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use artifact::blake3::sha256_hex as digest;
use artifact::json::{self, Value, json};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ToolRevs {
    pub aeneas: String,
    pub charon: String,
}

fn aeneas_rev(parsed: &Value) -> Option<String> {
    let pkgs = parsed.get("packages")?.as_seq()?;
    for pkg in pkgs {
        if pkg.get("name").and_then(|v| v.as_str()) == Some("aeneas") {
            return pkg.get("rev").and_then(|v| v.as_str()).map(str::to_owned);
        }
    }
    None
}

pub fn pinned_revs(root: &Path) -> Result<ToolRevs, String> {
    let manifest_path = root.join("research/lean/lake-manifest.json");
    let raw = fs::read_to_string(&manifest_path).map_err(|e| {
        format!(
            "Aeneas is not built: cannot read {}: {e}",
            manifest_path.display()
        )
    })?;
    let parsed: Value = json::from_str(&raw).map_err(|e| e.to_string())?;
    let aeneas = aeneas_rev(&parsed).ok_or_else(|| {
        "Aeneas package missing from research/lean/lake-manifest.json".to_string()
    })?;
    let repo = aeneas_repo(root, &aeneas)?;
    let pin_out = Command::new("git")
        .args([
            "-C",
            &repo.to_string_lossy(),
            "show",
            &format!("{aeneas}:charon-pin"),
        ])
        .output()
        .map_err(|e| e.to_string())?;
    if !pin_out.status.success() {
        return Err(format!("cannot read charon-pin from Aeneas {aeneas}"));
    }
    let pin_text = String::from_utf8_lossy(&pin_out.stdout);
    let charon = pin_text
        .lines()
        .map(str::trim)
        .rfind(|line| !line.is_empty() && !line.starts_with('#'))
        .ok_or_else(|| "empty charon-pin in Aeneas repository".to_string())?
        .to_string();
    Ok(ToolRevs { aeneas, charon })
}

pub fn build_base(root: &Path) -> Result<PathBuf, String> {
    build_aeneas(root, "base", "Base Aeneas", &[])
}

pub fn build_float(root: &Path) -> Result<PathBuf, String> {
    if let Some(bin) = std::env::var_os("BAUX_AENEAS_FLOAT_BIN") {
        return Ok(PathBuf::from(bin));
    }
    let patches = vec![root.join("research/extraction/aeneas-float.patch")];
    build_aeneas(root, "float", "Float extension", &patches)
}

pub fn build_charon(root: &Path) -> Result<PathBuf, String> {
    charon_ext(root, "base", "Base Charon", &[])
}

fn aeneas_repo(root: &Path, rev: &str) -> Result<PathBuf, String> {
    let lake_pkg = root.join("research/lean/.lake/packages/aeneas");
    if has_commit(&lake_pkg, rev) {
        return Ok(lake_pkg);
    }
    let cache_repo = root.join(".cache/baux/tools/aeneas-repo");
    ensure_git(
        &cache_repo,
        "https://github.com/AeneasVerif/aeneas.git",
        rev,
        false,
    )?;
    Ok(cache_repo)
}

fn charon_repo(root: &Path, rev: &str) -> Result<PathBuf, String> {
    let cache_repo = root.join(".cache/baux/tools/charon-repo");
    ensure_git(
        &cache_repo,
        "https://github.com/AeneasVerif/charon.git",
        rev,
        true,
    )?;
    Ok(cache_repo)
}

fn has_commit(repo: &Path, rev: &str) -> bool {
    repo.join(".git").exists()
        && Command::new("git")
            .args([
                "-C",
                &repo.to_string_lossy(),
                "cat-file",
                "-e",
                &format!("{rev}^{{commit}}"),
            ])
            .status()
            .is_ok_and(|s| s.success())
}

fn ensure_git(repo: &Path, url: &str, rev: &str, submodules: bool) -> Result<(), String> {
    if let Some(parent) = repo.parent() {
        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    if !repo.join(".git").exists() {
        let status = Command::new("git")
            .args(["clone", "--filter=blob:none", url, &repo.to_string_lossy()])
            .status()
            .map_err(|e| e.to_string())?;
        if !status.success() {
            return Err(format!("git clone {url} failed"));
        }
    }
    if !has_commit(repo, rev) {
        let status = Command::new("git")
            .args(["-C", &repo.to_string_lossy(), "fetch", "origin", rev])
            .status()
            .map_err(|e| e.to_string())?;
        if !status.success() {
            return Err(format!("git fetch {rev} from {url} failed"));
        }
    }
    let head = Command::new("git")
        .args(["-C", &repo.to_string_lossy(), "rev-parse", "HEAD"])
        .output()
        .map_err(|e| e.to_string())?;
    let current = String::from_utf8_lossy(&head.stdout).trim().to_string();
    let sub_missing = submodules && !repo.join("crates/minirust/Cargo.toml").exists();
    if current != rev || sub_missing {
        let status = Command::new("git")
            .args(["-C", &repo.to_string_lossy(), "checkout", "-f", rev])
            .status()
            .map_err(|e| e.to_string())?;
        if !status.success() {
            return Err(format!("git checkout {rev} failed"));
        }
        if submodules {
            let sub = Command::new("git")
                .args([
                    "-C",
                    &repo.to_string_lossy(),
                    "submodule",
                    "update",
                    "--init",
                    "--recursive",
                ])
                .status()
                .map_err(|e| e.to_string())?;
            if !sub.success() {
                return Err("git submodule update failed for Charon".to_string());
            }
        }
    }
    Ok(())
}

fn charon_ext(root: &Path, tag: &str, label: &str, patches: &[PathBuf]) -> Result<PathBuf, String> {
    if let Ok(bin) = std::env::var("BAUX_CHARON_BIN") {
        let p = PathBuf::from(bin);
        if p.exists() {
            return Ok(p);
        }
    }
    let revs = pinned_revs(root)?;
    let base = charon_repo(root, &revs.charon)?;
    let identity = patch_identity(&revs.charon, patches)?;
    let parent = root.join(".cache/baux/tools");
    fs::create_dir_all(&parent).map_err(|e| e.to_string())?;
    let dest = parent.join(format!("charon-{tag}-{}", &identity[..16]));
    prepare_charon(&base, &dest, &revs.charon, patches, &identity, label)?;
    compile_charon(&parent, &dest, &identity, root)
}

fn build_aeneas(
    root: &Path,
    tag: &str,
    label: &str,
    patches: &[PathBuf],
) -> Result<PathBuf, String> {
    if let Ok(bin) = std::env::var("BAUX_AENEAS_BIN") {
        let p = PathBuf::from(bin);
        if p.exists() {
            return Ok(p);
        }
    }
    let revs = pinned_revs(root)?;
    let base = aeneas_repo(root, &revs.aeneas)?;
    let charon_src = charon_repo(root, &revs.charon)?;
    let mut id_seed = format!("{}:{}", revs.aeneas, revs.charon);
    let identity = patch_identity(&id_seed, patches)?;
    id_seed.clear();
    let parent = root.join(".cache/baux/tools");
    fs::create_dir_all(&parent).map_err(|e| e.to_string())?;
    let dest = parent.join(format!("aeneas-{tag}-{}", &identity[..16]));
    if !dest.join("patch.sha256").exists() {
        populate_aeneas(&base, &charon_src, &dest, &revs.aeneas, patches, &identity)?;
    }
    verify_cache(&dest, &identity, label, "_build")?;
    compile_aeneas(&dest, &revs.aeneas, tag, &identity)
}

fn patch_identity(revision: &str, patches: &[PathBuf]) -> Result<String, String> {
    let mut payload = revision.as_bytes().to_vec();
    for patch in patches {
        let bytes = fs::read(patch).map_err(|e| format!("{}: {e}", patch.display()))?;
        payload.extend_from_slice(&bytes);
    }
    Ok(digest(&payload))
}

fn extract_archive(base: &Path, dest: &Path, rev: &str) -> Result<(), String> {
    if dest.exists() {
        fs::remove_dir_all(dest).map_err(|e| format!("{}: {e}", dest.display()))?;
    }
    fs::create_dir(dest).map_err(|e| format!("{}: {e}", dest.display()))?;
    let tar_path = dest.join(".archive.tar");
    let status = Command::new("git")
        .args([
            "-C",
            &base.to_string_lossy(),
            "archive",
            "--format=tar",
            "-o",
            &tar_path.to_string_lossy(),
            rev,
        ])
        .status()
        .map_err(|e| e.to_string())?;
    if !status.success() {
        return Err(format!("git archive {rev} failed"));
    }
    let untar = Command::new("tar")
        .args([
            "-xf",
            &tar_path.to_string_lossy(),
            "-C",
            &dest.to_string_lossy(),
        ])
        .status()
        .map_err(|e| e.to_string())?;
    let _ = fs::remove_file(&tar_path);
    if !untar.success() {
        return Err("tar extract failed".to_string());
    }
    Ok(())
}

fn apply_patches(
    dest: &Path,
    patches: &[PathBuf],
    identity: &str,
    skip_dir: &str,
) -> Result<(), String> {
    for patch in patches {
        let status = Command::new("patch")
            .args(["-p1", "-f", "-s", "-i", &patch.to_string_lossy()])
            .current_dir(dest)
            .status()
            .map_err(|e| e.to_string())?;
        if !status.success() {
            return Err(format!("patch apply failed for {}", patch.display()));
        }
    }
    fs::write(dest.join("patch.sha256"), format!("{identity}\n")).map_err(|e| e.to_string())?;
    let hashes = source_hashes(dest, skip_dir)?;
    let encoded = json::to_string(&hashes).map_err(|e| e.to_string())?;
    fs::write(dest.join("sources.json"), encoded).map_err(|e| e.to_string())
}

fn populate_aeneas(
    base: &Path,
    charon_src: &Path,
    dest: &Path,
    rev: &str,
    patches: &[PathBuf],
    identity: &str,
) -> Result<(), String> {
    extract_archive(base, dest, rev)?;
    let charon = dest.join("charon");
    if charon.exists() {
        fs::remove_dir(&charon).map_err(|e| e.to_string())?;
    }
    symlink(charon_src, &charon).map_err(|e| e.to_string())?;
    apply_patches(dest, patches, identity, "_build")
}

fn verify_cache(dest: &Path, identity: &str, label: &str, skip_dir: &str) -> Result<(), String> {
    let stamp = fs::read_to_string(dest.join("patch.sha256")).map_err(|e| e.to_string())?;
    if stamp.trim() != identity {
        return Err(format!("{label} identity mismatch"));
    }
    let sources_path = dest.join("sources.json");
    if !sources_path.exists() {
        return Err(format!(
            "Missing source manifest at {}",
            sources_path.display()
        ));
    }
    let recorded: BTreeMap<String, String> =
        json::from_str(&fs::read_to_string(&sources_path).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;
    let current = source_hashes(dest, skip_dir)?;
    if recorded != current {
        return Err(format!(
            "{label} source cache was modified after patch application"
        ));
    }
    Ok(())
}

fn source_hashes(path: &Path, skip_dir: &str) -> Result<BTreeMap<String, String>, String> {
    let mut out = BTreeMap::new();
    let mut stack = Vec::new();
    walk_hashes(path, Path::new(""), skip_dir, &mut stack, &mut out)?;
    Ok(out)
}

fn walk_hashes(
    dir: &Path,
    rel: &Path,
    skip_dir: &str,
    stack: &mut Vec<PathBuf>,
    out: &mut BTreeMap<String, String>,
) -> Result<(), String> {
    let cur = fs::canonicalize(dir).map_err(|e| e.to_string())?;
    if stack.contains(&cur) {
        return Ok(());
    }
    stack.push(cur);
    for entry in fs::read_dir(dir).map_err(|e| e.to_string())? {
        let entry = entry.map_err(|e| e.to_string())?;
        let path = entry.path();
        let child_rel = rel.join(entry.file_name());
        if child_rel
            .components()
            .any(|c| c.as_os_str() == skip_dir || c.as_os_str() == ".git")
        {
            continue;
        }
        let rel_str = child_rel.to_string_lossy().to_string();
        if matches!(
            rel_str.as_str(),
            "patch.sha256" | "sources.json" | "build.json"
        ) {
            continue;
        }
        let file_type = entry.file_type().map_err(|e| e.to_string())?;
        if file_type.is_symlink() {
            let target = match fs::canonicalize(&path) {
                Ok(t) => t,
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
                Err(e) => return Err(e.to_string()),
            };
            let meta = fs::metadata(&target).map_err(|e| e.to_string())?;
            if meta.is_dir() {
                walk_hashes(&target, &child_rel, skip_dir, stack, out)?;
            } else if meta.is_file() {
                let bytes = fs::read(&target).map_err(|e| e.to_string())?;
                out.insert(rel_str, digest(&bytes));
            }
        } else if file_type.is_dir() {
            walk_hashes(&path, &child_rel, skip_dir, stack, out)?;
        } else if file_type.is_file() {
            let bytes = fs::read(&path).map_err(|e| e.to_string())?;
            out.insert(rel_str, digest(&bytes));
        }
    }
    stack.pop();
    Ok(())
}

fn compile_aeneas(dest: &Path, rev: &str, tag: &str, identity: &str) -> Result<PathBuf, String> {
    let exe = dest.join("src/_build/default/main.exe");
    let receipt = dest.join("build.json");
    if let (Ok(raw), Some(sha)) = (fs::read_to_string(&receipt), file_digest(&exe)?) {
        let val: Value = json::from_str(&raw).unwrap_or_else(|_| Value::null());
        if val == json!({ "binary_sha256": sha, "identity": identity }) {
            return Ok(exe);
        }
    }
    let switch = std::env::var("BAUX_AENEAS_SWITCH").unwrap_or_else(|_| "forester".to_string());
    let version = format!("{rev}+baux-{tag}-{}", &identity[..16]);
    let status = Command::new("opam")
        .args([
            "exec", "--switch", &switch, "--", "dune", "build", "main.exe",
        ])
        .current_dir(dest.join("src"))
        .env("AENEAS_VERSION", version)
        .stdout(Stdio::from(std::io::stderr()))
        .status()
        .map_err(|e| e.to_string())?;
    if !status.success() {
        return Err("dune build main.exe failed".to_string());
    }
    let sha = file_digest(&exe)?.ok_or("missing compiled main.exe")?;
    let payload = json!({ "binary_sha256": sha, "identity": identity });
    fs::write(
        &receipt,
        json::to_string(&payload).map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?;
    Ok(exe)
}

fn prepare_charon(
    base: &Path,
    dest: &Path,
    rev: &str,
    patches: &[PathBuf],
    identity: &str,
    label: &str,
) -> Result<(), String> {
    if !dest.join("patch.sha256").exists() {
        extract_archive(base, dest, rev)?;
        let sub = dest.join("crates/minirust");
        if sub.exists() {
            fs::remove_dir(&sub).map_err(|e| e.to_string())?;
        }
        symlink(base.join("crates/minirust"), &sub).map_err(|e| e.to_string())?;
        apply_patches(dest, patches, identity, "target")?;
    }
    verify_cache(dest, identity, label, "target")
}

fn seed_target(parent: &Path, target: &Path, root: &Path) -> Result<(), String> {
    if target.exists() {
        return Ok(());
    }
    let mut candidates = Vec::new();
    for entry in fs::read_dir(parent).map_err(|e| e.to_string())? {
        let path = entry.map_err(|e| e.to_string())?.path();
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
        let cand = path.join("charon/target");
        if name.starts_with("charon-") && cand.exists() && cand != *target {
            let mtime = cand.metadata().and_then(|m| m.modified()).ok();
            candidates.push((mtime, cand));
        }
    }
    candidates.sort_by_key(|a| std::cmp::Reverse(a.0));
    let fallback = root.join(".cache/baux/tools/aeneas/charon-staging/target");
    let bootstrap = candidates
        .into_iter()
        .map(|(_, p)| p)
        .next()
        .unwrap_or(fallback);
    if bootstrap.exists() {
        let _ = Command::new("cp")
            .args([
                "-c",
                "-R",
                &bootstrap.to_string_lossy(),
                &target.to_string_lossy(),
            ])
            .status();
    }
    Ok(())
}

fn compile_charon(
    parent: &Path,
    dest: &Path,
    identity: &str,
    root: &Path,
) -> Result<PathBuf, String> {
    let project = dest.join("charon");
    let target = project.join("target");
    seed_target(parent, &target, root)?;
    let exe = target.join("release/charon");
    let driver = target.join("release/charon-driver");
    let receipt = dest.join("build.json");
    let expected = json!({
        "charon_sha256": file_digest(&exe)?,
        "driver_sha256": file_digest(&driver)?,
        "identity": identity,
    });
    let current = fs::read_to_string(&receipt)
        .ok()
        .and_then(|s| json::from_str::<Value>(&s).ok());
    if current.as_ref() != Some(&expected) || !exe.exists() {
        let status = Command::new("cargo")
            .args([
                "build",
                "--locked",
                "--release",
                "--bin",
                "charon",
                "--bin",
                "charon-driver",
            ])
            .current_dir(&project)
            .env_remove("RUSTUP_TOOLCHAIN")
            .env_remove("RUSTC")
            .stdout(Stdio::from(std::io::stderr()))
            .status()
            .map_err(|e| e.to_string())?;
        if !status.success() {
            return Err("charon build failed".to_string());
        }
        let fresh = json!({
            "charon_sha256": file_digest(&exe)?,
            "driver_sha256": file_digest(&driver)?,
            "identity": identity,
        });
        fs::write(
            &receipt,
            json::to_string(&fresh).map_err(|e| e.to_string())?,
        )
        .map_err(|e| e.to_string())?;
    }
    Ok(exe)
}

fn file_digest(path: &Path) -> Result<Option<String>, String> {
    if !path.exists() {
        return Ok(None);
    }
    let bytes = fs::read(path).map_err(|e| e.to_string())?;
    Ok(Some(digest(&bytes)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

    fn tmp_dir(tag: &str) -> PathBuf {
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let base =
            std::env::temp_dir().join(format!("baux-extract-{tag}-{}-{seq}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let _ = fs::create_dir_all(&base);
        base
    }

    #[test]
    fn test_symlink() {
        let root = tmp_dir("symlink");
        let ext = root.join("external");
        fs::create_dir_all(ext.join("sub")).unwrap();
        fs::write(ext.join("sub/secret.txt"), b"payload").unwrap();
        fs::write(root.join("plain.txt"), b"local").unwrap();
        symlink(&ext, &root.join("linked")).expect("symlink creation should succeed");

        let hashes = source_hashes(&root, "missing").unwrap();
        assert!(
            hashes.contains_key("plain.txt"),
            "plain file must be hashed"
        );
        assert!(
            hashes.contains_key("linked/sub/secret.txt"),
            "symlink target subtree must be hashed: {hashes:?}"
        );
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn test_selfref() {
        let root = tmp_dir("cycle");
        fs::create_dir_all(root.join("a")).unwrap();
        fs::write(root.join("a/x.txt"), b"x").unwrap();
        // a -> root: a self-referential symlink must terminate.
        symlink(&root, &root.join("a/loop")).expect("symlink creation should succeed");
        let hashes = source_hashes(&root, "missing").unwrap();
        assert!(
            hashes.contains_key("a/x.txt"),
            "base content must be hashed"
        );
        let _ = fs::remove_dir_all(&root);
    }
}
