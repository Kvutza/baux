use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use super::pages_env::env_json;
use super::{augmented_path, run_checked};
use crate::{pages_repl, pages_verify};

const ROOT_FILES: [&str; 11] = [
    "style.css",
    "katex.min.css",
    "forester.js",
    "coi-serviceworker.js",
    "forest.json",
    "favicon.ico",
    "favicon-16x16.png",
    "favicon-32x32.png",
    "apple-touch-icon.png",
    "android-chrome-192x192.png",
    "android-chrome-512x512.png",
];

fn copy_rw(src: &Path, dst: &Path) -> Result<(), String> {
    let _ = fs::remove_file(dst);
    fs::copy(src, dst).map_err(|e| format!("copy {} -> {}: {e}", src.display(), dst.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(dst, fs::Permissions::from_mode(0o644));
    }
    Ok(())
}

fn clean_bundle(bundle_dir: &Path) -> Result<(), String> {
    if !bundle_dir.exists() {
        fs::create_dir_all(bundle_dir).map_err(|e| e.to_string())?;
        return Ok(());
    }
    for entry in fs::read_dir(bundle_dir).map_err(|e| e.to_string())? {
        let entry = entry.map_err(|e| e.to_string())?;
        let name = entry.file_name();
        if name == ".jj" || name == ".git" {
            continue;
        }
        let p = entry.path();
        if p.is_dir() {
            fs::remove_dir_all(&p).map_err(|e| e.to_string())?;
        } else {
            fs::remove_file(&p).map_err(|e| e.to_string())?;
        }
    }
    Ok(())
}

fn copy_filtered(src: &Path, dst: &Path) -> Result<(), String> {
    fs::create_dir_all(dst).map_err(|e| e.to_string())?;
    for entry in fs::read_dir(src).map_err(|e| e.to_string())? {
        let entry = entry.map_err(|e| e.to_string())?;
        let path = entry.path();
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if name_str.starts_with('.') || name_str == "forest" || name_str == "node_modules" {
            continue;
        }
        let target = dst.join(&name);
        if path.is_dir() {
            copy_filtered(&path, &target)?;
        } else {
            let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("");
            if matches!(
                ext,
                "xml" | "xsl" | "map" | "env" | "sh" | "ml" | "mli" | "toml"
            ) || name_str == "site_data.js"
            {
                continue;
            }
            copy_rw(&path, &target)?;
        }
    }
    Ok(())
}

struct UiBundles {
    ui_js: PathBuf,
    oxcaml_js: PathBuf,
}

fn build_ui(root: &Path) -> Result<UiBundles, String> {
    println!("o|pages [1/4]: building OCaml WebGL CAD UI & OxCaml JS bundles (admin/ui)...");
    let ui_dir = root.join("admin/ui");
    let ui_switch = if std::env::var("HOME")
        .map(|h| PathBuf::from(h).join(".opam/5.2.0+ox/bin/dune").is_file())
        .unwrap_or(false)
    {
        "--switch=5.2.0+ox"
    } else {
        "--switch=forester"
    };
    run_checked(
        Command::new("opam")
            .args([
                "exec",
                ui_switch,
                "--",
                "dune",
                "build",
                "./baux_ui.js",
                "./oxcaml_eval.js",
            ])
            .current_dir(&ui_dir),
        "dune build",
    )?;
    let ui_js = ui_dir.join("_build/default/baux_ui.js");
    if !ui_js.is_file() {
        return Err(format!("missing compiled UI bundle: {}", ui_js.display()));
    }
    let oxcaml_js = ui_dir.join("_build/default/oxcaml_eval.js");
    if !oxcaml_js.is_file() {
        return Err(format!(
            "missing compiled OxCaml evaluator bundle: {}",
            oxcaml_js.display()
        ));
    }
    Ok(UiBundles { ui_js, oxcaml_js })
}

fn copy_theme(theme_dir: &Path, output_dir: &Path) -> Result<(), String> {
    for entry in fs::read_dir(theme_dir).map_err(|e| e.to_string())? {
        let entry = entry.map_err(|e| e.to_string())?;
        let p = entry.path();
        if !p.is_file() {
            continue;
        }
        let ext = p.extension().and_then(|e| e.to_str()).unwrap_or("");
        let fname = entry.file_name();
        let fname_str = fname.to_string_lossy();
        if matches!(ext, "xsl" | "css")
            || (ext == "js" && matches!(fname_str.as_ref(), "forester.js" | "coi-serviceworker.js"))
        {
            copy_rw(&p, &output_dir.join(&fname))?;
        }
    }
    Ok(())
}

fn render_html(output_dir: &Path) -> Result<(), String> {
    let mut xml_files = Vec::new();
    for entry in fs::read_dir(output_dir).map_err(|e| e.to_string())? {
        let entry = entry.map_err(|e| e.to_string())?;
        let p = entry.path();
        if p.extension().and_then(|e| e.to_str()) == Some("xml") {
            let fname = entry.file_name().to_string_lossy().to_string();
            if !fname.starts_with("unstable-") {
                xml_files.push(fname);
            }
        }
    }
    xml_files.sort();
    for xml_name in &xml_files {
        let html_name = xml_name.trim_end_matches(".xml").to_string() + ".html";
        run_checked(
            Command::new("xsltproc")
                .args(["--nonet", "-o", &html_name, "default.xsl", xml_name])
                .current_dir(output_dir),
            "xsltproc",
        )?;
    }

    for (src_name, dst_name) in [
        ("baux-0001.html", "index.html"),
        ("baux-0007.html", "docs.html"),
        ("baux-0004.html", "simulation.html"),
    ] {
        let src_html = output_dir.join(src_name);
        if !src_html.is_file() {
            return Err(format!(
                "expected compiled tree missing: {}",
                src_html.display()
            ));
        }
        copy_rw(&src_html, &output_dir.join(dst_name))?;
    }
    Ok(())
}

fn build_forest(root: &Path, ui: &UiBundles, cad_env: &str) -> Result<(PathBuf, PathBuf), String> {
    println!("o|pages [3/4]: building Forester site...");
    let forest_dir = root.join("forest");
    let theme_dir = forest_dir.join("theme");
    let output_dir = forest_dir.join("output");
    if output_dir.exists() {
        fs::remove_dir_all(&output_dir).map_err(|e| e.to_string())?;
    }
    run_checked(
        Command::new("opam")
            .args([
                "exec",
                "--switch=forester",
                "--",
                "forester",
                "build",
                "forest.toml",
            ])
            .current_dir(&forest_dir),
        "forester build",
    )?;
    copy_theme(&theme_dir, &output_dir)?;
    render_html(&output_dir)?;

    let out_assets = output_dir.join("assets");
    fs::create_dir_all(&out_assets).map_err(|e| e.to_string())?;
    copy_rw(&ui.ui_js, &out_assets.join("baux_ui.js"))?;
    copy_rw(&ui.oxcaml_js, &out_assets.join("oxcaml_eval.js"))?;
    for asset_name in ["webgpu_bridge.js", "webgpu_worker.js"] {
        let src = theme_dir.join(asset_name);
        if !src.is_file() {
            return Err(format!("missing theme runtime asset: {}", src.display()));
        }
        copy_rw(&src, &out_assets.join(asset_name))?;
    }
    fs::write(out_assets.join("baux_env.json"), cad_env).map_err(|e| e.to_string())?;
    Ok((output_dir, out_assets))
}

fn stage_bundle(
    root: &Path,
    output_dir: &Path,
    bundle_dir: &Path,
    ui: &UiBundles,
    cad_env: &str,
) -> Result<PathBuf, String> {
    let theme_dir = root.join("forest/theme");
    clean_bundle(bundle_dir)?;
    let bundle_assets = bundle_dir.join("assets");
    fs::create_dir_all(&bundle_assets).map_err(|e| e.to_string())?;

    for entry in fs::read_dir(output_dir).map_err(|e| e.to_string())? {
        let entry = entry.map_err(|e| e.to_string())?;
        let p = entry.path();
        let fname = entry.file_name().to_string_lossy().to_string();
        if p.is_file() && fname.ends_with(".html") && !fname.starts_with("unstable-") {
            copy_rw(&p, &bundle_dir.join(&fname))?;
        }
    }

    for rel_name in ROOT_FILES {
        let from_out = output_dir.join(rel_name);
        let from_theme = theme_dir.join(rel_name);
        let src = if from_out.is_file() {
            from_out
        } else if from_theme.is_file() {
            from_theme
        } else {
            return Err(format!("missing runtime asset: {rel_name}"));
        };
        copy_rw(&src, &bundle_dir.join(rel_name))?;
    }

    for dir_name in ["fonts", "LICENSES"] {
        let from_out = output_dir.join(dir_name);
        let from_theme = theme_dir.join(dir_name);
        if from_out.is_dir() {
            copy_filtered(&from_out, &bundle_dir.join(dir_name))?;
        } else if from_theme.is_dir() {
            copy_filtered(&from_theme, &bundle_dir.join(dir_name))?;
        }
    }

    copy_rw(&ui.ui_js, &bundle_assets.join("baux_ui.js"))?;
    copy_rw(&ui.oxcaml_js, &bundle_assets.join("oxcaml_eval.js"))?;
    for asset_name in ["webgpu_bridge.js", "webgpu_worker.js"] {
        copy_rw(&theme_dir.join(asset_name), &bundle_assets.join(asset_name))?;
    }
    fs::write(bundle_assets.join("baux_env.json"), cad_env).map_err(|e| e.to_string())?;
    fs::write(bundle_dir.join(".nojekyll"), b"").map_err(|e| e.to_string())?;
    Ok(bundle_assets)
}

fn resolve_wasm(root: &Path) -> Result<PathBuf, String> {
    println!("o|pages [3.5/4]: building WASM extension & staging Pyodide assets...");
    let env_wasm = std::env::var("BAUX_WASM_SO").ok().and_then(|val| {
        let trimmed = val.trim();
        if trimmed.is_empty() {
            return None;
        }
        let p = PathBuf::from(trimmed);
        let p = if p.is_absolute() { p } else { root.join(p) };
        p.is_file().then_some(p)
    });
    if let Some(p) = env_wasm {
        return Ok(p);
    }
    let buck2_out = Command::new(root.join("admin/tools/buck2w"))
        .args(["build", "//:baux-py-wasm", "--show-output"])
        .env("PATH", augmented_path())
        .current_dir(root)
        .stderr(Stdio::inherit())
        .output()
        .map_err(|e| format!("buck2w build //:baux-py-wasm: {e}"))?;
    if !buck2_out.status.success() {
        return Err(format!(
            "buck2w build //:baux-py-wasm exited with {}",
            buck2_out.status
        ));
    }
    let buck2_stdout = String::from_utf8(buck2_out.stdout)
        .map_err(|e| format!("buck2w output was not UTF-8: {e}"))?;
    let wasm_rel = buck2_stdout
        .lines()
        .find_map(|line| {
            let trimmed = line.trim();
            trimmed
                .strip_prefix("root//:baux-py-wasm ")
                .or_else(|| trimmed.strip_prefix("//:baux-py-wasm "))
        })
        .map(str::trim)
        .map(PathBuf::from)
        .ok_or_else(|| {
            format!("buck2w did not report //:baux-py-wasm output path: {buck2_stdout}")
        })?;
    let wasm_so = if wasm_rel.is_absolute() {
        wasm_rel
    } else {
        root.join(wasm_rel)
    };
    if !wasm_so.is_file() {
        return Err(format!(
            "missing compiled wasm extension: {}",
            wasm_so.display()
        ));
    }
    Ok(wasm_so)
}

pub fn build(root: &Path, bundle_dir: &Path) -> Result<(), String> {
    let ui = build_ui(root)?;
    println!("o|pages [2/4]: assembling FUSE.jl 3D CAD environments...");
    let cad_env = env_json(root)?;
    let (output_dir, out_assets) = build_forest(root, &ui, &cad_env)?;
    let bundle_assets = stage_bundle(root, &output_dir, bundle_dir, &ui, &cad_env)?;
    let wasm_so = resolve_wasm(root)?;

    let stage_dirs = [out_assets, bundle_assets];
    pages_repl::stage_repl(
        root,
        &pages_repl::ReplStageConfig {
            wasm_so: Some(&wasm_so),
            assets_dirs: &stage_dirs,
            cache_dir: None,
            offline: false,
            zip_only: false,
        },
    )?;

    println!("o|pages [4/4]: stamping SRI hashes and running security check...");
    pages_verify::stamp_sri(bundle_dir)?;
    pages_verify::stamp_assets(&output_dir, bundle_dir)?;
    pages_verify::verify_bundle(bundle_dir)?;
    println!("o|pages: built & verified {}", bundle_dir.display());
    Ok(())
}
