use clap::Subcommand;
use std::fs;
use std::io::{self, Read, Write};
use std::path::Path;
use std::process::{Command, Stdio};

use baux_tooling::build::BuildSystem;

mod agy;
mod cabi;
use crate::ext_ops as extract;
mod gpu;
use gpu as gpu_inv;
pub(crate) mod site;
pub(crate) mod tex;

use cabi::{check_contract, ensure_cache, verify_cabi};

#[derive(Subcommand)]
pub enum ResearchAction {
    /// Check all Lean proofs and the typed experiment contract.
    #[command(
        long_about = "Check all Lean proofs and the typed experiment contract.\n\nThe default \
                      reuses Lake's local build cache. Use --via-build to route the Lean build \
                      through the selected Buck2 or Bazel target. Both paths currently use the \
                      host's pinned Lake toolchain."
    )]
    Check {
        /// Route the Lean build through Buck2 or Bazel instead of local Lake.
        #[arg(long = "via-build", visible_alias = "isolated", alias = "clean")]
        via_build: bool,
    },
    /// Check extraction and report compiled theorem dependencies for all Rust
    /// roots.
    Coverage,
    /// Check selected Lean modules and their dependencies in one incremental
    /// Lake build. Use `research check` for extraction, ABI checks and the
    /// experiment contract.
    Module {
        /// Fully qualified names, e.g. BauxResearch.Semantics.Dispatch.
        #[arg(required = true, value_name = "MODULE")]
        modules: Vec<String>,
    },
    /// Recheck accepted proofs with every kernel shipped by Lean (requires
    /// bubblewrap).
    Audit,
    /// Show the checked research frontier.
    #[command(visible_alias = "st")]
    Status,
    /// List formalized construction topics.
    #[command(
        visible_alias = "ls",
        long_about = "List formalized construction topics.\n\nAn optional query performs a \
                      case-insensitive substring filter. Use `show TOPIC` to read one complete \
                      construction record."
    )]
    List {
        /// Keep only topics containing this text.
        query: Option<String>,
    },
    /// Show a construction or Lean declaration.
    #[command(
        alias = "inspect",
        long_about = "Show a construction or Lean declaration.\n\nA construction topic is read \
                      immediately from the research catalogue. A fully qualified Lean declaration \
                      is elaborated in the pinned baux environment and reports its type, axioms, \
                      home module, and minimal import."
    )]
    Show {
        /// Exact construction topic or fully qualified Lean declaration.
        name: String,
        /// Print the complete proof or definition body.
        #[arg(short, long)]
        body: bool,
        /// Load all of Mathlib instead of the baux import closure.
        #[arg(long, visible_alias = "all-mathlib")]
        mathlib: bool,
    },
    /// Search for an exact proof of a Lean proposition.
    #[command(
        alias = "suggest",
        long_about = "Search for an exact proof of a Lean proposition.\n\nThis runs Lean's \
                      indexed `exact?` search. The result is a candidate, not an accepted \
                      theorem; place it in a declaration and run `./baux research check` for \
                      kernel replay. Pass '-' to read the proposition from standard input."
    )]
    Prove {
        /// Closed proposition, or '-' to read it from standard input.
        proposition: String,
        /// Load all of Mathlib instead of the baux import closure.
        #[arg(long, visible_alias = "all-mathlib")]
        mathlib: bool,
    },
    /// Search Mathlib by mathematical meaning or Lean type structure.
    #[command(long_about = "Search Mathlib by mathematical meaning or Lean type \
                            structure.\n\nThe default sends a natural-language query through \
                            Mathlib's LeanSearch client. --structural sends Lean syntax through \
                            its Loogle client. Search results are discovery evidence; inspect a \
                            result with `show`, then kernel-check any theorem that uses it.")]
    Search {
        /// Natural-language question or Loogle structural pattern.
        query: String,
        /// Interpret the query as a Loogle type pattern.
        #[arg(long)]
        structural: bool,
    },
    /// Start a persistent Lean proof session.
    Repl,
    /// Extract the production optimizer decision law from Rust into Lean.
    #[command(
        long_about = "Extract the production optimizer decision law from Rust into \
                      Lean.\n\nCharon reads the selected Rust call graph and emits LLBC; Aeneas \
                      translates that LLBC into the checked Lean model under \
                      BauxResearch/Generated. The locally cached tools must match the \
                      repository's pinned commits. Use --check to reject drift without modifying \
                      tracked files."
    )]
    Extract {
        /// Verify that the checked-in Lean translation matches the current Rust
        /// source.
        #[arg(long)]
        check: bool,
        /// Probe selected Rust roots into retained cache artifacts, without
        /// changing checked-in Lean.
        #[arg(long, value_name = "RUST_PATH", conflicts_with = "check")]
        probe: Vec<String>,
        /// Build the tracked experimental FloatLib extension over the pinned
        /// Aeneas revision.
        #[arg(long)]
        floats: bool,
        /// Probe the local production optimizer crate at the current JJ
        /// revision. Without --probe, regenerate or check the tracked
        /// scalar coordinate kernel.
        #[arg(long)]
        local: bool,
        /// Probe the full production crate so public ask/tell roots remain
        /// reachable.
        #[arg(long, requires_all = ["local", "probe"])]
        production: bool,
        /// Keep matching Rust items opaque during a probe while retaining their
        /// signatures.
        #[arg(long, value_name = "RUST_PATH", requires = "probe")]
        opaque: Vec<String>,
        /// Make matching Rust items transparent, overriding a broader opaque
        /// boundary.
        #[arg(long, value_name = "RUST_PATH", requires = "probe")]
        include: Vec<String>,
    },
    /// Import an Anti-Gravity conversation as compact research context.
    #[command(
        long_about = "Import an Anti-Gravity conversation from its local SQLite store.\n\nBy \
                      default this prints the newest context summary followed by accepted user \
                      and assistant turns after that summary. Use --full for the complete human \
                      transcript and --tools to include tool calls. The database is opened \
                      read-only and step payloads are decoded in-process."
    )]
    Import {
        /// Anti-Gravity conversation UUID.
        conversation: String,
        /// Print the complete human transcript instead of resuming from the
        /// newest summary.
        #[arg(long)]
        full: bool,
        /// Include tool names and arguments; tool output remains omitted.
        #[arg(long)]
        tools: bool,
        /// Write the import to this file instead of standard output.
        #[arg(short, long)]
        output: Option<std::path::PathBuf>,
    },
    /// Emit type-directed LaTeX and compile PDF from checked Lean modules.
    Tex(tex::TexArgs),
    /// Build, verify, or serve the static interactive verification portal
    /// (`docs/site/`)
    Site {
        /// Check that generated portal data is up to date without rewriting
        /// files
        #[arg(long)]
        check: bool,
        /// Serve `docs/site/` locally over an embedded native Rust HTTP server
        #[arg(long)]
        serve: bool,
        /// Port for `--serve` (default: 8410)
        #[arg(long, default_value_t = 8410)]
        port: u16,
    },
    /// Compatibility spelling for the old catalogue command.
    #[command(hide = true)]
    Catalogue { topic: Option<String> },
    /// Produce a multi-target kernel scorecard from captured GPU binaries, PTX,
    /// SASS, or Metal archives.
    KernelScorecard {
        /// Captured GPU artifact file or directory.
        path: std::path::PathBuf,
        /// Optional substring filter on kernel name.
        #[arg(long)]
        kernel: Option<String>,
    },
    /// Diff two captured GPU artifact directories and report only changed
    /// kernels and aggregate deltas.
    KernelDiff {
        /// Baseline capture file or directory.
        before: std::path::PathBuf,
        /// Candidate capture file or directory.
        after: std::path::PathBuf,
    },
    /// Extract a bounded basic-block or hazard instruction window (max 60
    /// lines) for a kernel.
    KernelSlice {
        /// Captured GPU artifact file or directory.
        path: std::path::PathBuf,
        /// Exact kernel entry name.
        #[arg(long)]
        kernel: String,
        /// Hazard class (`spill`, `fp64`, `rcp`, `trap`, `bsync`, `mma`) or
        /// basic-block/mnemonic substring.
        #[arg(long)]
        filter: Option<String>,
        /// Context lines around each matched instruction (capped at 25).
        #[arg(long, default_value_t = 8)]
        context: usize,
    },
}

pub fn run(
    root: &std::path::Path,
    action: ResearchAction,
    build_system: BuildSystem,
) -> Result<(), String> {
    match action {
        ResearchAction::Tex(args) => tex::run(root, &args),
        ResearchAction::Site { check, serve, port } => site(root, check, serve, port),
        ResearchAction::Extract {
            check,
            probe,
            floats,
            local,
            production,
            opaque,
            include,
        } => extract::extract(
            root,
            &extract::ExtractOpts {
                check,
                probe: &probe,
                floats,
                local,
                production,
                opaque: &opaque,
                include: &include,
            },
        ),
        other => run_research(root, other, build_system),
    }
}

fn run_research(
    root: &std::path::Path,
    action: ResearchAction,
    build_system: BuildSystem,
) -> Result<(), String> {
    match action {
        ResearchAction::Check { via_build } => check(root, build_system, via_build),
        ResearchAction::Coverage => coverage(root),
        ResearchAction::Module { modules } => {
            let mut command = Command::new("sh");
            command
                .arg(root.join("research/lean/module.sh"))
                .arg(root)
                .args(modules);
            crate::execute(command)
        }
        ResearchAction::Audit => {
            require_sandbox()?;
            check(root, build_system, false)?;
            let mut command = Command::new("lake");
            command
                .current_dir(root.join("research/lean"))
                .args(["check", "--paranoid"]);
            crate::execute(command)?;
            println!("baux: Lean proofs independently rechecked");
            Ok(())
        }
        ResearchAction::Status => {
            print!("{}", gpu_inv::report(root)?);
            catalogue(root, Some("frontier"))
        }
        ResearchAction::List { query } => list(root, query.as_deref()),
        ResearchAction::Show {
            name,
            body,
            mathlib,
        } => show(root, &name, body, mathlib),
        ResearchAction::Prove {
            proposition,
            mathlib,
        } => prove(root, &proposition, mathlib),
        ResearchAction::Search { query, structural } => search(root, &query, structural),
        ResearchAction::Repl => {
            let mut command = Command::new("lake");
            command
                .current_dir(root.join("research/lean"))
                .args(["exe", "repl"]);
            crate::execute(command)
        }
        ResearchAction::Import {
            conversation,
            full,
            tools,
            output,
        } => agy::import(&conversation, full, tools, output.as_deref()),
        ResearchAction::Catalogue { topic } => catalogue(root, topic.as_deref()),
        other => run_kernel(other),
    }
}

fn run_kernel(action: ResearchAction) -> Result<(), String> {
    let val = match action {
        ResearchAction::KernelScorecard { path, kernel } => {
            baux::artifact::gpu::inspect::inspect_filtered(&path, kernel.as_deref())?
        }
        ResearchAction::KernelDiff { before, after } => {
            baux::artifact::gpu::inspect::diff_directories(&before, &after)?
        }
        ResearchAction::KernelSlice {
            path,
            kernel,
            filter,
            context,
        } => {
            baux::artifact::gpu::inspect::slice_kernel(&path, &kernel, filter.as_deref(), context)?
        }
        _ => unreachable!("handled by run"),
    };
    println!(
        "{}",
        baux::artifact::json::pretty_string(&val).map_err(|e| e.to_string())?
    );
    Ok(())
}

fn require_sandbox() -> Result<(), String> {
    let sandbox = std::env::var_os("COMPARATOR_BWRAP").unwrap_or_else(|| "bwrap".into());
    let available = Command::new(&sandbox)
        .arg("--version")
        .output()
        .is_ok_and(|output| output.status.success());
    if available {
        Ok(())
    } else {
        Err(
            "Lean's sandboxed audit requires bubblewrap; run `./baux research audit` on a Linux \
             host with bwrap installed"
                .to_owned(),
        )
    }
}

fn check_sources(root: &Path) -> Result<(), String> {
    for (floats, local) in [(false, false), (true, false), (false, true)] {
        extract::extract(
            root,
            &extract::ExtractOpts {
                check: true,
                floats,
                local,
                ..Default::default()
            },
        )?;
    }
    Ok(())
}

fn coverage(root: &Path) -> Result<(), String> {
    check_sources(root)?;
    let mut build = Command::new("sh");
    build
        .arg(root.join("research/lean/module.sh"))
        .arg(root)
        .args([
            "BauxResearch",
            "BauxResearch.Semantics.Optimizer",
            "BauxResearch.Coverage",
        ]);
    crate::execute(build)?;
    let output = Command::new("lake")
        .current_dir(root.join("research/lean"))
        .args(["env", "lean", "--run", "BauxResearch/Coverage.lean"])
        .args(extract::proof_roots())
        .stderr(Stdio::inherit())
        .output()
        .map_err(|err| format!("Lean dependency audit: {err}"))?;
    if !output.status.success() {
        return Err(format!(
            "Lean dependency audit failed: {} {}",
            output.status,
            String::from_utf8_lossy(&output.stdout)
        ));
    }
    let path = root.join(".cache/baux/coverage.json");
    fs::write(&path, output.stdout).map_err(|err| err.to_string())?;
    println!("Theorem dependency report written to {}", path.display());
    Ok(())
}

fn check(root: &Path, build_system: BuildSystem, via_build: bool) -> Result<(), String> {
    println!("o|research [1/6]: verifying Charon/Aeneas Rust -> Lean extraction...");
    check_sources(root)?;
    println!("o|research [2/6]: checking Lean naming policy...");
    gpu_inv::lint_names(root)?;
    let target = if via_build {
        println!("o|research [3/6]: building //research/lean:check via build system...");
        let artifact = build_system.build_artifact(root, "//research/lean:check")?;
        fs::read_to_string(&artifact.path).map_err(|error| {
            format!(
                "cannot read checked Lean artifact {}: {error}",
                artifact.path.display()
            )
        })?
    } else {
        println!("o|research [3/6]: building BauxResearch via Lake...");
        ensure_cache(root)?;
        let mut build = Command::new("lake");
        // Share the graph and check the numerical proof even if the native library
        // exists.
        build.current_dir(root.join("research/lean")).args([
            "build",
            "BauxResearch",
            "BauxCabi",
            "+BauxResearch.Semantics.Numerical:olean",
            "numerical",
        ]);
        crate::execute(build)?;
        println!("o|research [4/6]: verifying Rust <-> Lean 4 C-ABI parity...");
        verify_cabi(root)?;
        println!("o|research [5/6]: running `lake env lean --run Main.lean`...");
        let output = Command::new("lake")
            .current_dir(root.join("research/lean"))
            .args(["env", "lean", "--run", "Main.lean"])
            .stderr(Stdio::inherit())
            .output()
            .map_err(|error| format!("cannot run checked Lean target: {error}"))?;
        if !output.status.success() {
            return Err("checked Lean target executable failed".into());
        }
        String::from_utf8(output.stdout)
            .map_err(|error| format!("Lean target output is not UTF-8: {error}"))?
    };
    println!("o|research [6/6]: verifying numerical C-ABI & research contract...");
    baux_tooling::numerical::verify(root, build_system)?;
    if !via_build {
        check_site(root)?;
    }
    check_contract(root, &target)?;
    print!("{}", gpu_inv::check(root)?);
    println!("baux: Lean optimizer formalization checked");
    Ok(())
}

fn site(root: &Path, check: bool, serve: bool, port: u16) -> Result<(), String> {
    site::run(root, check, serve, port)
}

fn check_site(root: &Path) -> Result<(), String> {
    site::verify_fresh(root)
}

fn show(root: &Path, name: &str, body: bool, mathlib: bool) -> Result<(), String> {
    let contents = read_catalogue(root)?;
    if let Some(card) = find_card(&contents, name) {
        if body || mathlib {
            return Err("--body and --mathlib apply only to Lean declarations".to_owned());
        }
        println!("CONSTRUCTION {card}");
        return Ok(());
    }
    if !name.contains('.') {
        return Err(format!(
            "unknown construction `{}`; run `./baux research list`",
            name.trim()
        ));
    }
    inspect(root, name, body, mathlib)
}

fn inspect(root: &Path, declaration: &str, body: bool, all_mathlib: bool) -> Result<(), String> {
    let declaration = declaration.trim();
    if !declaration_ok(declaration) {
        return Err(format!(
            "invalid Lean declaration `{declaration}`; use a fully qualified name"
        ));
    }
    let body = if body {
        format!("#print {declaration}\n")
    } else {
        String::new()
    };
    let imports = if all_mathlib {
        "import Mathlib\nimport BauxResearch"
    } else {
        "import BauxResearch"
    };
    let input = format!(
        "{imports}\n\n#check @{declaration}\n{body}#print axioms {declaration}\n#find_home \
         {declaration}\n#min_imports in\n#check @{declaration}\n"
    );
    lean_stdin(root, &input)
}

fn prove(root: &Path, proposition: &str, all_mathlib: bool) -> Result<(), String> {
    let mut standard_input = String::new();
    let proposition = if proposition == "-" {
        io::stdin()
            .read_to_string(&mut standard_input)
            .map_err(|error| format!("could not read proposition: {error}"))?;
        standard_input.trim()
    } else {
        proposition.trim()
    };
    if proposition.is_empty() || proposition.contains('\n') || proposition.contains('\r') {
        return Err("Lean proposition must be one nonempty line".to_owned());
    }
    let imports = if all_mathlib {
        "import Mathlib\nimport BauxResearch"
    } else {
        "import BauxResearch"
    };
    let input = format!("{imports}\n\nexample : {proposition} := by\n  exact?\n");
    lean_stdin(root, &input)
}

fn search(root: &Path, query: &str, structural: bool) -> Result<(), String> {
    let query = query.trim();
    if query.is_empty() || query.contains('\n') || query.contains('\r') {
        return Err("theorem query must be one nonempty line".to_owned());
    }
    let command = if structural {
        format!("#loogle {query}")
    } else {
        let mut sentence = query.to_owned();
        if !sentence.ends_with(['.', '?']) {
            sentence.push('?');
        }
        format!("#leansearch {}", lean_string(&sentence))
    };
    lean_stdin(root, &format!("import Mathlib\n\n{command}\n"))
}

fn lean_string(value: &str) -> String {
    let mut output = String::with_capacity(value.len() + 2);
    output.push('"');
    for character in value.chars() {
        match character {
            '"' => output.push_str("\\\""),
            '\\' => output.push_str("\\\\"),
            character => output.push(character),
        }
    }
    output.push('"');
    output
}

fn lean_stdin(root: &Path, input: &str) -> Result<(), String> {
    let mut child = Command::new("lake")
        .current_dir(root.join("research/lean"))
        .args(["env", "lean", "--stdin"])
        .stdin(Stdio::piped())
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit())
        .spawn()
        .map_err(|error| format!("could not start Lean: {error}"))?;
    child
        .stdin
        .take()
        .ok_or_else(|| "could not open Lean input".to_owned())?
        .write_all(input.as_bytes())
        .map_err(|error| format!("could not send input to Lean: {error}"))?;
    let status = child
        .wait()
        .map_err(|error| format!("could not wait for Lean: {error}"))?;
    if status.success() {
        Ok(())
    } else {
        Err(format!("Lean feedback failed with {status}"))
    }
}

fn declaration_ok(declaration: &str) -> bool {
    !declaration.is_empty()
        && !declaration.starts_with('.')
        && !declaration.ends_with('.')
        && !declaration.contains("..")
        && declaration.split('.').all(|part| {
            part.chars()
                .next()
                .is_some_and(|character| character.is_ascii_alphabetic() || character == '_')
                && part.chars().all(|character| {
                    character.is_ascii_alphanumeric() || character == '_' || character == '\''
                })
        })
}

fn catalogue(root: &Path, topic: Option<&str>) -> Result<(), String> {
    let contents = read_catalogue(root)?;
    let Some(topic) = topic else {
        println!("{contents}");
        return Ok(());
    };
    if let Some(card) = find_card(&contents, topic) {
        println!("CONSTRUCTION {card}");
        return Ok(());
    }
    let topics = contents
        .split("\nCONSTRUCTION ")
        .skip(1)
        .filter_map(|card| card.lines().next())
        .collect::<Vec<_>>()
        .join(", ");
    Err(format!(
        "unknown construction `{topic}`; available topics: {topics}"
    ))
}

fn list(root: &Path, query: Option<&str>) -> Result<(), String> {
    let contents = read_catalogue(root)?;
    let query = query.map(str::trim).filter(|query| !query.is_empty());
    let matches = topics(&contents)
        .filter(|topic| {
            query.is_none_or(|query| {
                topic
                    .to_ascii_lowercase()
                    .contains(&query.to_ascii_lowercase())
            })
        })
        .collect::<Vec<_>>();
    if matches.is_empty() {
        return Err(format!(
            "no construction topic matches `{}`; run `./baux research list`",
            query.unwrap_or("")
        ));
    }
    for topic in matches {
        println!("{topic}");
    }
    Ok(())
}

fn read_catalogue(root: &Path) -> Result<String, String> {
    fs::read_to_string(root.join("docs/mathlib-constructions.txt"))
        .map_err(|error| format!("could not read construction catalogue: {error}"))
}

fn topics(contents: &str) -> impl Iterator<Item = &str> {
    contents
        .split("\nCONSTRUCTION ")
        .skip(1)
        .filter_map(|card| card.lines().next())
}

fn find_card<'a>(contents: &'a str, topic: &str) -> Option<&'a str> {
    contents
        .split("\nCONSTRUCTION ")
        .skip(1)
        .find(|card| card.lines().next().is_some_and(|name| name == topic.trim()))
}

#[cfg(test)]
mod tests {
    use crate::ext_ops::extract_slice::{compare_translation, validate_llbc};

    #[test]
    fn test_modules() {
        use clap::Parser;

        let base = ["baux", "research", "module"];
        assert!(crate::Cli::try_parse_from(base).is_err());
        let names = [
            "BauxResearch.Semantics.Dispatch",
            "BauxResearch.Semantics.Kernel",
        ];
        let cli = crate::Cli::try_parse_from(base.into_iter().chain(names)).unwrap();
        assert!(matches!(
            cli.action,
            Some(crate::Action::Research {
                command: super::ResearchAction::Module { modules }
            }) if modules == names
        ));
    }

    #[test]
    fn incomplete_llbc() {
        assert!(validate_llbc(br#"{"has_errors": false}"#).is_ok());
        for bytes in [
            br#"{"has_errors": true}"#.as_slice(),
            br#"{"has_errors": "false"}"#.as_slice(),
            br#"{}"#.as_slice(),
            b"partial JSON".as_slice(),
        ] {
            assert!(validate_llbc(bytes).is_err());
        }
    }

    use super::{declaration_ok, find_card, lean_string, topics};

    #[test]
    fn missing_extractor() {
        let root =
            std::env::temp_dir().join(format!("baux-missing-extractor-{}", std::process::id()));
        std::fs::create_dir(&root).unwrap();
        for check in [false, true] {
            let error = super::extract::extract(
                &root,
                &super::extract::ExtractOpts {
                    check,
                    ..super::extract::ExtractOpts::default()
                },
            )
            .unwrap_err();
            assert!(error.contains("Aeneas"), "{error}");
            assert!(error.contains("is not built"), "{error}");
        }
        std::fs::remove_dir(root).unwrap();
    }

    #[test]
    fn stale_translation() {
        let root = std::env::temp_dir().join(format!("baux-extract-test-{}", std::process::id()));
        let lean = root.join("lean");
        let fresh = root.join("fresh");
        let relative = "BauxResearch/Generated/Optimizer";
        for base in [&lean, &fresh] {
            std::fs::create_dir_all(base.join(relative)).unwrap();
            for name in ["Types.lean", "Funs.lean"] {
                std::fs::write(base.join(relative).join(name), "original").unwrap();
            }
        }
        assert!(compare_translation(&lean, &fresh).is_ok());
        std::fs::write(fresh.join(relative).join("Funs.lean"), "changed decision").unwrap();
        assert!(
            compare_translation(&lean, &fresh)
                .unwrap_err()
                .contains("is stale")
        );
        std::fs::remove_file(fresh.join(relative).join("Funs.lean")).unwrap();
        assert!(compare_translation(&lean, &fresh).is_err());
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn exact_topic() {
        let text = "Heading\nCONSTRUCTION parameter\nfirst\nCONSTRUCTION parameters\nsecond\n";
        assert_eq!(find_card(text, "parameter"), Some("parameter\nfirst"));
        assert_eq!(
            find_card(text, " parameters "),
            Some("parameters\nsecond\n")
        );
        assert!(find_card(text, "param").is_none());
        assert!(find_card(text, "missing").is_none());
    }

    #[test]
    fn topic_names() {
        let text = "Heading\nCONSTRUCTION parameter\nfirst\nCONSTRUCTION regret\nsecond\n";
        assert_eq!(topics(text).collect::<Vec<_>>(), ["parameter", "regret"]);
    }

    #[test]
    fn declaration_names() {
        assert!(declaration_ok("BauxResearch.Optimization.Rate.expected"));
        assert!(declaration_ok("Metric.mem_closedBall'"));
        assert!(!declaration_ok(""));
        assert!(!declaration_ok("Rate.expected\n#eval 1"));
        assert!(!declaration_ok("Rate..expected"));
        assert!(!declaration_ok("Rate.expected x"));
    }

    #[test]
    fn query_string() {
        assert_eq!(
            lean_string("say \"hello\" \\"),
            "\"say \\\"hello\\\" \\\\\""
        );
    }
}
