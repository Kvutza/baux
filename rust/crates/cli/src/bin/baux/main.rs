use clap::{Parser, Subcommand};
use std::env;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};
use tooling::build::BuildSystem;

mod check;
mod cli_radar;
mod cuda_tune;
mod exec;
mod experiment;
#[path = "research/extract.rs"]
mod ext_ops;
mod incremental;
mod pages;
mod pages_repl;
mod pages_verify;
mod performance;
mod research;
mod run_log;
#[path = "research/site/aeneas.rs"]
mod site_aeneas;
#[path = "research/site/lean.rs"]
mod site_lean;
#[path = "research/site/llbc.rs"]
mod site_llbc;
#[path = "research/site/payload.rs"]
mod site_payload;
#[path = "research/site/registry.rs"]
mod site_registry;
mod work;

#[derive(Parser)]
#[command(
    name = "baux",
    bin_name = "./baux",
    version = env!("CARGO_PKG_VERSION"),
    about = "Black-Box Optimization and Verification Engine",
    disable_help_subcommand = true,
)]
struct Cli {
    #[command(subcommand)]
    action: Option<Action>,

    /// Auto-format and fix tracked files in place.
    #[arg(long, global = true)]
    fix: bool,

    /// Verify or test all targets across the repository.
    #[arg(long, global = true)]
    all: bool,
}

#[derive(clap::Args, Clone, Debug, Default)]
pub struct BuildArgs {
    /// Optional target names or aliases to build (default: native engine).
    pub targets: Vec<String>,
    /// Build and verify distribution wheels instead of Buck2 targets.
    #[arg(long)]
    pub distribution: bool,
    /// Output directory for distribution wheels.
    #[arg(long, default_value = "dist")]
    pub out: PathBuf,
    /// Run the supported Python test suite for each wheel.
    #[arg(long)]
    pub tests: bool,
}

#[derive(clap::Args, Clone, Debug, Default)]
pub struct TestArgs {
    /// Run all targets across the repository.
    #[arg(long)]
    pub all: bool,

    /// Test target names, aliases, or filters (e.g., parity, resident,
    /// compiler, //...).
    pub targets: Vec<String>,
}

#[derive(Subcommand)]
enum Action {
    /// Build workspace targets or distribution artifacts.
    #[command(visible_alias = "b")]
    Build(BuildArgs),

    /// Prepare or publish the macOS, Linux, and Rust distributions.
    Release {
        /// Upload the prepared bundle to PyPI and crates.io.
        #[arg(long)]
        publish: bool,
    },

    /// Run test suites (parity, resident, compiler, all, or specific targets).
    #[command(visible_alias = "t")]
    Test(TestArgs),

    /// Self-adjusting incremental verification (Acar RSP change propagation).
    Sac {
        #[command(subcommand)]
        command: tooling::sac::SacAction,
    },

    /// Execute an experiment manifest (*.json, *.py).
    #[command(visible_alias = "r", alias = "exec")]
    Run(exec::ExecArgs),

    /// Run local Metal 4 BO-EP pretraining & proactive preflight checks.
    Train {
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        args: Vec<String>,
    },

    /// Verify working copy invariants, formatting, and tree hygiene (default
    /// when omitted).
    #[command(visible_alias = "c", alias = "gate", alias = "fmt")]
    Check(check::CheckArgs),

    /// Find, start, or resume a Beads task for this JJ workspace.
    #[command(hide = true)]
    Context(work::Context),
    /// Show task progress or record a checkpoint against the current revision.
    #[command(hide = true)]
    Feedback(work::Feedback),
    #[command(hide = true)]
    Names,
    /// Browse, diff, and serve saved experiment runs.
    #[command(alias = "history", hide = true)]
    Runs(run_log::RunsArgs),
    /// Inspect source reachability and performance evidence.
    #[command(hide = true)]
    Radar {
        #[command(subcommand)]
        command: cli_radar::RadarAction,
    },
    /// Inspect and gate BO plus generation performance evidence.
    #[command(hide = true)]
    Perf {
        #[command(subcommand)]
        command: tooling::radar::PerformanceAction,
    },
    /// Work on the checked optimizer theory.
    #[command(hide = true)]
    Research {
        #[command(subcommand)]
        command: research::ResearchAction,
    },
    /// Emit type-directed LaTeX and compile PDF from checked Lean modules.
    #[command(hide = true)]
    Tex(research::tex::TexArgs),
    /// Build, verify, and serve the Python-free static website & Playground.
    #[command(hide = true)]
    Pages {
        #[command(subcommand)]
        command: pages::PagesAction,
    },
    /// Tune CUDA kernels on T4/A10G accelerators.
    #[command(name = "cuda-tune-t4", hide = true)]
    CudaTuneT4 {
        config: PathBuf,
        #[arg(long)]
        out: PathBuf,
    },
}

fn main() -> ExitCode {
    tooling::terminal::finish(run())
}

fn run_release(root: &Path, publish: bool) -> Result<(), String> {
    let mut cmd = Command::new("uv");
    cmd.current_dir(root).args([
        "run",
        "--no-project",
        "--with",
        "click",
        "--python",
        "3.14",
        "python",
        "-m",
        "admin.tools.release",
    ]);
    if publish {
        cmd.arg("--publish");
    }
    tooling::execute(cmd)
}

fn buck_out(root: &Path, target: &str) -> Option<PathBuf> {
    let buck = root.join("admin/tools/buck2w");
    if !buck.is_file() {
        return None;
    }
    let out = Command::new(&buck)
        .current_dir(root)
        .args(["build", "--show-full-output", target])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let key = target.trim_start_matches("//");
    let needle = format!("{key} ");
    let text = String::from_utf8(out.stdout).ok()?;
    for line in text.lines() {
        if let Some((_, dir)) = line.split_once(&needle) {
            return Some(PathBuf::from(dir.trim()));
        }
    }
    None
}

fn run_train(root: &Path, args: &[String], engine: BuildSystem) -> Result<(), String> {
    let _ = engine;
    let site = buck_out(root, "//:python-site");
    let plat = match (std::env::consts::OS, std::env::consts::ARCH) {
        ("macos", "aarch64") => Some("osx-arm64"),
        ("linux", "x86_64") => Some("linux-x86_64"),
        ("linux", "aarch64") => Some("linux-aarch64"),
        _ => None,
    };
    let testenv_py = plat
        .and_then(|p| buck_out(root, &format!("//admin/buck2/pythondeps:testenv-py314-{p}")))
        .map(|d| d.join("bin/python3.14"))
        .filter(|p| p.is_file());
    let mut cmd = if let Some(py) = testenv_py {
        let mut c = Command::new(py);
        c.current_dir(root).args(["-m", "baux.experimental.train"]);
        c
    } else {
        let mut c = Command::new("uv");
        c.current_dir(root).args([
            "run",
            "--python",
            "3.14",
            "python",
            "-m",
            "baux.experimental.train",
        ]);
        c
    };
    if let Some(site_dir) = site {
        let mut paths = vec![site_dir, root.join("admin"), root.to_path_buf()];
        if let Some(existing) = std::env::var_os("PYTHONPATH") {
            paths.extend(std::env::split_paths(&existing));
        }
        if let Ok(joined) = std::env::join_paths(paths) {
            cmd.env("PYTHONPATH", joined);
        }
    }
    cmd.args(args);
    tooling::execute(cmd)
}

fn run_tests(root: &Path, args: &TestArgs, engine: BuildSystem) -> Result<(), String> {
    if args.all {
        engine.test_all(root)
    } else if args.targets.is_empty() {
        engine.test_targets(root, &["parity".to_string()])
    } else {
        engine.test_targets(root, &args.targets)
    }
}

fn dispatch_tool(root: &Path, action: Action, engine: BuildSystem) -> Result<(), String> {
    match action {
        Action::Context(args) => work::context(root, args),
        Action::Feedback(args) => work::feedback(root, args),
        Action::Names => tooling::names::cli(root, &[], false),
        Action::Runs(args) => run_log::run(root, args),
        Action::Radar { command } => cli_radar::run(root, command),
        Action::Perf { command } => performance::run(root, command),
        Action::Research { command } => research::run(root, command, engine),
        Action::Tex(args) => research::tex::run(root, &args),
        Action::Pages { command } => pages::run(root, command),
        Action::Sac { command } => tooling::sac::run_cli(root, command),
        Action::CudaTuneT4 { config, out } => cuda_tune::run(root, &config, &out),
        _ => unreachable!("handled in run"),
    }
}

fn run() -> Result<(), String> {
    let root = env::var_os("BUILD_WORKSPACE_DIRECTORY")
        .map(PathBuf::from)
        .map_or_else(|| env::current_dir().map_err(|error| error.to_string()), Ok)?;
    env::set_current_dir(&root).map_err(|error| error.to_string())?;
    let engine = BuildSystem::from_env();
    let cli = Cli::parse();

    match cli.action {
        Some(Action::Build(args)) => build(&root, &args, engine),
        Some(Action::Release { publish }) => run_release(&root, publish),
        Some(Action::Test(args)) => run_tests(&root, &args, engine),
        Some(Action::Run(args)) => exec::run(&root, args),
        Some(Action::Train { args }) => run_train(&root, &args, engine),
        Some(Action::Check(args)) => check::run(
            &root,
            check::CheckArgs {
                fix: args.fix || cli.fix,
                all: args.all || cli.all,
                ..args
            },
        ),
        Some(other) => dispatch_tool(&root, other, engine),
        None => check::run(
            &root,
            check::CheckArgs {
                fix: cli.fix,
                all: cli.all,
                ..Default::default()
            },
        ),
    }
}

pub(crate) use tooling::execute;

fn build(root: &Path, args: &BuildArgs, engine: BuildSystem) -> Result<(), String> {
    if args.distribution {
        if !args.targets.is_empty() {
            return Err("distribution builds do not accept Buck2 target names".into());
        }
        let mut cmd = Command::new("bash");
        cmd.current_dir(root)
            .arg("admin/tools/build-wheels")
            .arg(&args.out)
            .arg(if args.tests { "full" } else { "smoke" });
        return tooling::execute(cmd);
    }
    if args.tests {
        return Err("--tests requires --distribution".into());
    }
    let targets = &args.targets;
    if targets.is_empty() {
        println!("o|build: building native baux targets...");
        return engine.build_native(root);
    }
    match engine {
        BuildSystem::Buck2 => {
            let mut cmd = Command::new("./admin/tools/buck2w");
            cmd.current_dir(root)
                .arg("build")
                .arg("--console")
                .arg("auto")
                .args(targets);
            tooling::execute(cmd)
        }
        BuildSystem::Bazel => {
            let mut cmd = Command::new("bazel");
            cmd.current_dir(root).arg("build").args(targets);
            tooling::execute(cmd)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn release_args() {
        for (args, expected) in [
            (vec!["baux", "release"], false),
            (vec!["baux", "release", "--publish"], true),
        ] {
            let cli = Cli::try_parse_from(args).expect("valid release command");
            assert!(matches!(cli.action, Some(Action::Release { publish }) if publish == expected));
        }
    }

    #[test]
    fn cli_parsing() {
        let cli = Cli::try_parse_from([
            "baux",
            "exec",
            "study.json",
            "--rounds",
            "10",
            "--repetitions",
            "3",
            "--jobs",
            "4",
            "--device",
            "metal",
            "--seed",
            "42",
            "--arms",
            "base,enn",
            "--tasks",
            "tokagym",
            "--plan",
            "--plot",
            "--json-out",
            "out.json",
        ])
        .expect("must parse exec args");
        if let Some(Action::Run(e)) = cli.action {
            assert_eq!(e.spec, PathBuf::from("study.json"));
            assert_eq!(e.rounds, Some(10));
            assert_eq!(e.repetitions, Some(3));
            assert_eq!(e.jobs, Some(4));
            assert_eq!(e.device.as_deref(), Some("metal"));
            assert_eq!(e.seed, Some(42));
            assert_eq!(e.arms, vec!["base", "enn"]);
            assert_eq!(e.tasks, vec!["tokagym"]);
            assert!(e.plan);
            assert!(e.plot);
            assert_eq!(e.json_out.as_deref(), Some(Path::new("out.json")));
        } else {
            panic!("expected Action::Run");
        }

        let run_cli =
            Cli::try_parse_from(["baux", "run", "study.json"]).expect("must parse run args");
        assert!(matches!(run_cli.action, Some(Action::Run(_))));

        let b_cli = Cli::try_parse_from(["baux", "b"]).expect("must parse b");
        assert!(matches!(b_cli.action, Some(Action::Build(_))));

        let t_cli = Cli::try_parse_from(["baux", "t", "parity"]).expect("must parse t");
        assert!(matches!(t_cli.action, Some(Action::Test(_))));

        let hist = Cli::try_parse_from(["baux", "history", "--since", "today", "--json"])
            .expect("must parse history");
        assert!(matches!(hist.action, Some(Action::Runs(_))));

        let perf = Cli::try_parse_from(["baux", "perf", "show"]).expect("must parse perf");
        assert!(matches!(perf.action, Some(Action::Perf { .. })));

        let sac = Cli::try_parse_from(["baux", "sac", "plan", "--crate", "semantics", "--json"])
            .expect("must parse sac plan");
        assert!(matches!(sac.action, Some(Action::Sac { .. })));
    }
}
