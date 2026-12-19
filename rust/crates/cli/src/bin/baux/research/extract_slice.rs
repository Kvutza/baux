use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use super::ExtractOpts;

fn copy_tree(source: &Path, destination: &Path) -> Result<(), String> {
    fs::create_dir_all(destination)
        .map_err(|error| format!("cannot create {}: {error}", destination.display()))?;
    for entry in fs::read_dir(source)
        .map_err(|error| format!("cannot read {}: {error}", source.display()))?
    {
        let entry = entry.map_err(|error| error.to_string())?;
        let source_path = entry.path();
        let destination_path = destination.join(entry.file_name());
        if entry
            .file_type()
            .map_err(|error| error.to_string())?
            .is_dir()
        {
            copy_tree(&source_path, &destination_path)?;
        } else {
            fs::copy(&source_path, &destination_path).map_err(|error| {
                format!(
                    "cannot copy {} to {}: {error}",
                    source_path.display(),
                    destination_path.display()
                )
            })?;
        }
    }
    Ok(())
}

fn collect_files(root: &Path, path: &Path, files: &mut Vec<PathBuf>) -> Result<(), String> {
    for entry in
        fs::read_dir(path).map_err(|error| format!("cannot read {}: {error}", path.display()))?
    {
        let entry = entry.map_err(|error| error.to_string())?;
        let entry_path = entry.path();
        if entry
            .file_type()
            .map_err(|error| error.to_string())?
            .is_dir()
        {
            collect_files(root, &entry_path, files)?;
        } else {
            files.push(
                entry_path
                    .strip_prefix(root)
                    .map_err(|error| error.to_string())?
                    .to_owned(),
            );
        }
    }
    Ok(())
}

fn file_sha(path: &Path) -> Result<String, String> {
    let bytes =
        fs::read(path).map_err(|error| format!("cannot read {}: {error}", path.display()))?;
    Ok(baux::artifact::blake3::sha256_hex(&bytes))
}

pub(crate) fn tree_digest(root: &Path) -> Result<String, String> {
    let mut files = Vec::new();
    collect_files(root, root, &mut files)?;
    let mut keyed: Vec<(String, PathBuf)> = files
        .into_iter()
        .map(|relative| {
            let posix = relative
                .components()
                .map(|c| c.as_os_str().to_string_lossy())
                .collect::<Vec<_>>()
                .join("/");
            (posix, relative)
        })
        .collect();
    keyed.sort_by(|(a, _), (b, _)| a.cmp(b));
    let mut framed = Vec::new();
    for (posix, relative) in keyed {
        let name = posix.as_bytes();
        let bytes = fs::read(root.join(&relative)).map_err(|error| error.to_string())?;
        framed.extend_from_slice(&(name.len() as u64).to_le_bytes());
        framed.extend_from_slice(name);
        framed.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
        framed.extend_from_slice(&bytes);
    }
    Ok(baux::artifact::blake3::sha256_hex(&framed))
}

fn copy_slice(source: &Path, destination: &Path) -> Result<String, String> {
    if destination.exists() {
        fs::remove_dir_all(destination)
            .map_err(|error| format!("cannot clear {}: {error}", destination.display()))?;
    }
    let destination_src = destination.join("src");
    copy_tree(source, &destination_src)?;
    let source_digest = tree_digest(source)?;
    if source_digest != tree_digest(&destination_src)? {
        return Err("extraction slice does not match the production source tree".into());
    }
    Ok(source_digest)
}

pub(super) fn local_slice(root: &Path, cache: &Path) -> Result<(PathBuf, String), String> {
    let destination = cache.join("local-slice");
    if destination.exists() {
        fs::remove_dir_all(&destination)
            .map_err(|error| format!("cannot clear {}: {error}", destination.display()))?;
    }
    let destination_src = destination.join("src");
    copy_tree(&root.join("rust/crates/baux/optcore/src"), &destination_src)?;
    copy_tree(&root.join("rust/crates/baux/leaf/src"), &destination_src)?;
    let source_digest = tree_digest(&destination_src)?;
    fs::copy(
        root.join("research/extraction/local/lib.rs"),
        destination_src.join("lib.rs"),
    )
    .map_err(|error| format!("cannot install local extraction root: {error}"))?;
    let manifest = fs::read_to_string(root.join("research/extraction/local/Cargo.toml.in"))
        .map_err(|error| error.to_string())?
        .replace("@ROOT@", &root.to_string_lossy());
    fs::write(destination.join("Cargo.toml"), manifest).map_err(|error| error.to_string())?;
    Ok((destination, source_digest))
}

pub(super) fn semantics_slice(root: &Path, cache: &Path) -> Result<PathBuf, String> {
    let destination = cache.join("semantics-slice");
    copy_slice(&root.join("rust/crates/baux/semantics/src"), &destination)?;
    let lib_path = destination.join("src/lib.rs");
    let original = fs::read_to_string(&lib_path).map_err(|error| error.to_string())?;
    if !original.contains("min_adt_const_params") {
        fs::write(
            &lib_path,
            format!("#![feature(min_adt_const_params)]\n{original}"),
        )
        .map_err(|error| error.to_string())?;
    }
    let _ = fs::copy(root.join("Cargo.lock"), destination.join("Cargo.lock"));
    fs::write(
        destination.join("Cargo.toml"),
        "[workspace]\n\n[package]\nname = \"baux-semantics\"\nversion = \"0.0.1\"\nedition = \"2024\"\nrust-version = \"1.88\"\nlicense = \"MIT\"\npublish = false\n\n[features]\ndefault = []\ncuda = []\ncuda-device = []\ncuda-host = []\n\n[dependencies]\ndeser = { version = \"=0.9.1\", features = [\"derive\"] }\nrand = \"0.8\"\n",
    )
    .map_err(|error| error.to_string())?;
    Ok(destination)
}

pub(super) fn resolve_tools(
    root: &Path,
    opts: &ExtractOpts,
) -> Result<(tooling::extract_ext::ToolRevs, PathBuf, PathBuf), String> {
    let revs = tooling::extract_ext::pinned_revs(root)?;
    let aeneas = if opts.float_backend() {
        tooling::extract_ext::build_float(root)?
    } else {
        tooling::extract_ext::build_base(root)?
    };
    let charon = tooling::extract_ext::build_charon(root)?;
    require_tool(&aeneas, "Aeneas", &revs.aeneas)?;
    require_tool(&charon, "Charon", &revs.charon)?;
    Ok((revs, aeneas, charon))
}

fn probe_ext(root: &Path, opts: &ExtractOpts) -> Result<String, String> {
    let builder = root.join("rust/crates/tooling/src/extract_ext.rs");
    let base = if opts.floats {
        format!(
            "float_patch_sha256={}\nfloat_builder_sha256={}\n",
            file_sha(&root.join("research/extraction/aeneas-float.patch"))?,
            file_sha(&builder)?,
        )
    } else {
        String::new()
    };
    Ok(base)
}

fn jj_rev(root: &Path) -> Result<String, String> {
    let output = Command::new("jj")
        .current_dir(root)
        .args([
            "log",
            "-r",
            "@",
            "--no-graph",
            "--no-pager",
            "-T",
            "commit_id",
        ])
        .output()
        .map_err(|error| format!("cannot read local JJ revision: {error}"))?;
    if !output.status.success() {
        return Err(format!("cannot read local JJ revision: {}", output.status));
    }
    Ok(String::from_utf8(output.stdout)
        .map_err(|error| error.to_string())?
        .trim()
        .to_owned())
}

fn probe_source(
    root: &Path,
    opts: &ExtractOpts,
    slice_info: Option<&(PathBuf, String)>,
) -> Result<String, String> {
    if opts.production {
        return Ok(format!(
            "local_revision={}\nproduction_source_tree_sha256={}\nproduction_manifest_sha256={}\nproduction_extraction_root_sha256={}\n",
            jj_rev(root)?,
            tree_digest(&root.join("rust/crates/baux/src"))?,
            file_sha(&root.join("rust/crates/baux/Cargo.toml"))?,
            file_sha(&root.join("rust/crates/baux/src/extraction.rs"))?,
        ));
    }
    if opts.local {
        let (_, prod_digest) = slice_info.ok_or("local extraction slice was not prepared")?;
        return Ok(format!(
            "local_revision={}\nlocal_slice_manifest_sha256={}\nlocal_slice_root_sha256={}\nproduction_source_tree_sha256={prod_digest}\nproduction_extraction_root_sha256={}\n",
            jj_rev(root)?,
            file_sha(&root.join("research/extraction/local/Cargo.toml.in"))?,
            file_sha(&root.join("research/extraction/local/lib.rs"))?,
            file_sha(&root.join("rust/crates/baux/src/extraction.rs"))?,
        ));
    }
    Ok(String::new())
}

pub(super) fn init_probe(
    root: &Path,
    cache: &Path,
    opts: &ExtractOpts,
    revs: &tooling::extract_ext::ToolRevs,
    tools: (&Path, &Path),
    slice_info: Option<&(PathBuf, String)>,
) -> Result<Option<PathBuf>, String> {
    if opts.probe.is_empty() {
        return Ok(None);
    }
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_err(|error| error.to_string())?
        .as_nanos();
    let path = cache.join(format!("probe-{}-{stamp}", std::process::id()));
    fs::create_dir(&path).map_err(|error| error.to_string())?;
    let source_mode = opts.source_mode();
    fs::write(path.join("source.txt"), format!("{source_mode}\n"))
        .map_err(|error| error.to_string())?;
    for (name, items) in [
        ("roots.txt", opts.probe),
        ("opaque.txt", opts.opaque),
        ("include.txt", opts.include),
    ] {
        let body = if items.is_empty() {
            String::new()
        } else {
            format!("{}\n", items.join("\n"))
        };
        fs::write(path.join(name), body).map_err(|error| error.to_string())?;
    }
    let extension = probe_ext(root, opts)?;
    let source_binding = probe_source(root, opts, slice_info)?;
    let aeneas_rev = &revs.aeneas;
    let charon_rev = &revs.charon;
    fs::write(
        path.join("toolchain.txt"),
        format!(
            "aeneas_base={aeneas_rev}\ncharon={charon_rev}\naeneas_binary_sha256={}\ncharon_binary_sha256={}\nsource={source_mode}\n{extension}{source_binding}",
            file_sha(tools.0)?,
            file_sha(tools.1)?,
        ),
    )
    .map_err(|error| error.to_string())?;
    println!("baux: extraction probe evidence: {}", path.display());
    Ok(Some(path))
}

pub(super) fn resolve_source(
    root: &Path,
    opts: &ExtractOpts,
    _probe_root: Option<&Path>,
    slice_info: Option<&(PathBuf, String)>,
) -> Result<PathBuf, String> {
    if opts.production {
        return Ok(root.join("rust/crates/baux"));
    }
    if opts.local {
        return Ok(slice_info
            .ok_or("local extraction slice was not prepared")?
            .0
            .clone());
    }
    semantics_slice(root, &root.join(".cache/baux/aeneas"))
}

fn require_tool(path: &Path, name: &str, revision: &str) -> Result<(), String> {
    if path.is_file() {
        Ok(())
    } else {
        Err(format!(
            "{name} {} is not built at {}; install the pinned research toolchain before extraction",
            short_revision(revision),
            path.display()
        ))
    }
}

pub(super) fn short_revision(revision: &str) -> &str {
    &revision[..revision.len().min(7)]
}

pub(crate) fn compare_translation(lean_root: &Path, check_root: &Path) -> Result<(), String> {
    compare_family(lean_root, check_root, "BauxResearch/Generated/Optimizer")
}

pub(crate) fn compare_family(
    lean_root: &Path,
    check_root: &Path,
    relative: &str,
) -> Result<(), String> {
    let relative = Path::new(relative);
    for file in ["Types.lean", "Funs.lean"] {
        let tracked = lean_root.join(relative).join(file);
        let generated = check_root.join(relative).join(file);
        let tracked_bytes = fs::read(&tracked)
            .map_err(|error| format!("cannot read {}: {error}", tracked.display()))?;
        let generated_bytes = fs::read(&generated)
            .map_err(|error| format!("cannot read {}: {error}", generated.display()))?;
        if tracked_bytes != generated_bytes {
            return Err(format!(
                "{} is stale; run `./baux research extract`",
                tracked.display()
            ));
        }
    }
    Ok(())
}

pub(crate) fn validate_llbc(bytes: &[u8]) -> Result<(), String> {
    let value: baux::artifact::json::Value = baux::artifact::json::from_slice(bytes)
        .map_err(|error| format!("cannot parse Charon LLBC: {error}"))?;
    if value.get("has_errors").and_then(|flag| flag.as_bool()) != Some(false) {
        return Err("Charon LLBC reports errors or lacks an explicit error-free status".into());
    }
    Ok(())
}
