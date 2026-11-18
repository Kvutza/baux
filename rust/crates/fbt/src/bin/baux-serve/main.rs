//! Standalone local OpenAI-compatible Metal 4 server binary for `pi` and
//! `malvin`.

fn main() {
    if let Err(err) = run() {
        eprintln!("baux-serve: {err}");
        std::process::exit(1);
    }
}

#[cfg(target_os = "macos")]
fn run() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let mut checkpoint =
        std::path::PathBuf::from(".cache/baux/checkpoints/boep-coding-agent-final.safetensors");
    let mut tokenizer: Option<std::path::PathBuf> = None;
    let mut preset = String::from("agent_v1_swe_traces_1m");
    let mut host = String::from("127.0.0.1");
    let mut port: u16 = 8081;
    let mut model = String::from("baux-boep-mhc4");

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--checkpoint" => {
                checkpoint =
                    std::path::PathBuf::from(args.next().ok_or("--checkpoint requires a path")?);
            }
            "--tokenizer" => {
                tokenizer = Some(std::path::PathBuf::from(
                    args.next().ok_or("--tokenizer requires a path")?,
                ));
            }
            "--preset" => {
                preset = args
                    .next()
                    .ok_or("--preset requires a corpus preset name")?;
            }
            "--host" => {
                host = args.next().ok_or("--host requires a value")?;
            }
            "--port" => {
                let raw = args.next().ok_or("--port requires a port number")?;
                port = raw
                    .parse::<u16>()
                    .map_err(|e| format!("invalid --port {raw:?}: {e}"))?;
            }
            "--model" => {
                model = args.next().ok_or("--model requires an id")?;
            }
            "--help" | "-h" => {
                println!(
                    "Usage: baux-serve [--checkpoint PATH] [--tokenizer PATH | --preset PRESET] [--host 127.0.0.1] [--port 8081] [--model baux-boep-mhc4]"
                );
                return Ok(());
            }
            other => return Err(format!("unknown argument {other:?}")),
        }
    }

    let tok_path = match tokenizer {
        Some(path) => path,
        None => baux_fbt::bayes_op::corpus_dir(&preset)?.join("tokenizer.json"),
    };
    let server = baux_fbt::serve::ModelServer::load(&checkpoint, &tok_path, model)?;
    server.listen(&host, port)
}

#[cfg(not(target_os = "macos"))]
fn run() -> Result<(), String> {
    Err("baux-serve requires Apple Silicon Metal (macOS arm64)".into())
}
