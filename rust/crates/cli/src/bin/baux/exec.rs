use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};

use baux::artifact::json::{self, Value, json};
use baux::artifact::study::{CompiledStudy, MANIFEST_SCHEMA};
use baux_tooling::build::BuildSystem;
use clap::Args;

use super::{cuda_tune, experiment, incremental};

#[derive(Args, Clone, Debug, Default)]
pub struct ExecArgs {
    /// Path to a frozen JSON IR manifest (or '-' for stdin) or flat TOML spec.
    pub spec: PathBuf,
    #[arg(long)]
    pub rounds: Option<u32>,
    #[arg(long)]
    pub repetitions: Option<u32>,
    #[arg(long)]
    pub jobs: Option<usize>,
    #[arg(long)]
    pub device: Option<String>,
    #[arg(long)]
    pub seed: Option<u64>,
    #[arg(long, value_delimiter = ',')]
    pub arms: Vec<String>,
    #[arg(long, value_delimiter = ',')]
    pub tasks: Vec<String>,
    #[arg(long)]
    pub plan: bool,
    #[arg(long)]
    pub plot: bool,
    #[arg(long)]
    pub out: Option<PathBuf>,
    #[arg(long)]
    pub json_out: Option<PathBuf>,
}

struct StagedToml {
    path: PathBuf,
}

impl Drop for StagedToml {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

pub fn run(root: &Path, args: ExecArgs) -> Result<(), String> {
    let text = read_spec(&args.spec)?;
    let is_json = args.spec == Path::new("-")
        || args.spec.extension().and_then(|e| e.to_str()) == Some("json")
        || text.trim_start().starts_with('{');
    let result = if is_json {
        exec_json(root, &text, &args)?
    } else if matches!(args.device.as_deref(), Some("cuda" | "modal")) {
        exec_pretrain(root, &args.spec, &args, BuildSystem::from_env())?
    } else {
        experiment::run(root, &args.spec, args.rounds, BuildSystem::from_env())?;
        json!({ "kind": "toml", "spec": args.spec.to_string_lossy() })
    };
    write_result(args.json_out.as_deref(), &result)
}

fn read_spec(path: &Path) -> Result<String, String> {
    if path == Path::new("-") {
        let mut buf = String::new();
        std::io::stdin()
            .read_to_string(&mut buf)
            .map_err(|e| format!("read stdin manifest: {e}"))?;
        return Ok(buf);
    }
    fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))
}

pub(crate) fn write_result(path: Option<&Path>, value: &Value) -> Result<(), String> {
    let Some(target) = path else {
        return Ok(());
    };
    if let Some(parent) = target.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let encoded = json::pretty_string(value).map_err(|e| e.to_string())?;
    fs::write(target, encoded).map_err(|e| e.to_string())
}

fn stage_toml(root: &Path, label: &str, toml_text: &str) -> Result<StagedToml, String> {
    let dir = root.join(".cache/baux/exec");
    fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_err(|e| e.to_string())?
        .as_nanos();
    let path = dir.join(format!("{label}-{}-{nonce}.toml", std::process::id()));
    fs::write(&path, toml_text).map_err(|e| e.to_string())?;
    Ok(StagedToml { path })
}

fn exec_pretrain(
    root: &Path,
    toml_path: &Path,
    args: &ExecArgs,
    engine: BuildSystem,
) -> Result<Value, String> {
    if matches!(args.device.as_deref(), Some("cuda" | "modal")) {
        let out = args.out.clone().unwrap_or_else(|| {
            let nonce = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos());
            root.join(".cache/baux/runs/cuda").join(nonce.to_string())
        });
        cuda_tune::run(root, toml_path, &out)?;
        return Ok(json!({
            "kind": "pretrain",
            "device": args.device.as_deref().unwrap_or("cuda"),
            "output": out.to_string_lossy(),
        }));
    }
    experiment::run(root, toml_path, args.rounds, engine)?;
    Ok(json!({
        "kind": "pretrain",
        "device": args.device.as_deref().unwrap_or("metal"),
    }))
}

fn exec_json(root: &Path, text: &str, args: &ExecArgs) -> Result<Value, String> {
    let doc: Value = json::from_str(text).map_err(|e| format!("parse JSON manifest: {e}"))?;
    if let Some(schema) = doc.get("schema").and_then(|v| v.as_str())
        && schema != MANIFEST_SCHEMA
    {
        return Err(format!(
            "unsupported manifest schema '{schema}'; expected '{MANIFEST_SCHEMA}'"
        ));
    }
    let kind = doc
        .get("kind")
        .and_then(|v| v.as_str())
        .unwrap_or(if doc.get("cells").is_some() {
            "study"
        } else {
            ""
        });
    let engine = BuildSystem::from_env();
    match kind {
        "study" => {
            let study = if let Some(inner) = doc.get("study") {
                CompiledStudy::from_value(inner.clone())?
            } else {
                CompiledStudy::from_json(text)?
            };
            let opts = incremental::StudyExecOpts {
                rounds: args.rounds,
                repetitions: args.repetitions,
                jobs: args.jobs,
                device: args.device.clone(),
                seed: args.seed,
                arms: args.arms.clone(),
                tasks: args.tasks.clone(),
                plan_only: args.plan,
                plot: args.plot,
                manifest_json: Some(text.to_owned()),
            };
            incremental::execute_study(root, study, &opts)
        }
        "pretrain" => {
            let toml_text = if let Some(s) = doc.get("toml").and_then(|v| v.as_str()) {
                s.to_owned()
            } else if let Some(spec) = doc.get("spec") {
                baux::artifact::toml::pretty_string(spec).map_err(|e| e.to_string())?
            } else {
                return Err("pretrain manifest requires 'toml' or 'spec'".into());
            };
            if args.plan {
                let spec = baux::config::ExperimentSpec::parse(&toml_text)?;
                let compiled = spec.compile()?;
                println!(
                    "Pretrain plan: model={:?} recipe={:?} rounds={} window={:?} device={}",
                    compiled.model,
                    compiled.data_recipe,
                    args.rounds.unwrap_or(compiled.rounds()),
                    compiled.window_tokens,
                    args.device.as_deref().unwrap_or("metal"),
                );
                return Ok(json!({ "kind": "plan", "pretrain": toml_text }));
            }
            let staged = stage_toml(root, "pretrain", &toml_text)?;
            exec_pretrain(root, &staged.path, args, engine)
        }
        "hardcaml" | "ocaml" | "program" => {
            let spec = doc
                .get("spec")
                .ok_or_else(|| format!("{kind} manifest requires 'spec'"))?;
            let toml_text = baux::artifact::toml::pretty_string(spec).map_err(|e| e.to_string())?;
            if args.plan {
                println!("{kind} plan:\n{toml_text}");
                return Ok(json!({ "kind": "plan", "spec": toml_text }));
            }
            let staged = stage_toml(root, kind, &toml_text)?;
            experiment::run(root, &staged.path, args.rounds, engine)?;
            Ok(json!({ "kind": kind }))
        }
        other => Err(format!(
            "unknown manifest kind '{other}'; expected study/pretrain/hardcaml/ocaml/program"
        )),
    }
}
