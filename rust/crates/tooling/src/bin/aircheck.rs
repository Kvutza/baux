//! Metal 4 AIR verifier CLI (`airdump` JSON -> CFG + Z3 checks).

use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;

use clap::Parser;
use tooling::air::{AirDoc, AirOpts, MAX_TG, check_kernel};

#[derive(Parser)]
struct Options {
    #[arg(long)]
    require_f32_tg: bool,
    #[arg(long)]
    forbid_fast_math: bool,
    #[arg(long, default_value_t = 128)]
    threads: u64,
    files: Vec<PathBuf>,
}

fn main() -> ExitCode {
    let opts = Options::parse();
    if opts.files.is_empty() {
        eprintln!("aircheck: provide at least one airdump JSON file");
        return ExitCode::from(2);
    }
    let cfg = AirOpts {
        require_f32: opts.require_f32_tg,
        forbid_fast: opts.forbid_fast_math,
        threads: opts.threads,
    };
    let mut failed = false;
    for path in &opts.files {
        let raw = match fs::read_to_string(path) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("aircheck: {}: {e}", path.display());
                return ExitCode::FAILURE;
            }
        };
        let doc: AirDoc = match artifact::json::from_str(&raw) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("aircheck: {}: {e}", path.display());
                return ExitCode::FAILURE;
            }
        };
        for k in &doc.kernels {
            let errs = check_kernel(k, cfg);
            if errs.is_empty() {
                println!(
                    "[ok]   @{} ({}): tg={}B/{MAX_TG}B",
                    k.name,
                    path.display(),
                    k.tg_total_bytes
                );
            } else {
                failed = true;
                println!("[fail] @{} ({}):", k.name, path.display());
                for e in errs {
                    println!("  - {e}");
                }
            }
        }
    }
    if failed {
        ExitCode::FAILURE
    } else {
        ExitCode::SUCCESS
    }
}
