//! Module graph report for one crate (see `sac::graph`).

use std::path::PathBuf;
use std::process::ExitCode;

use baux_tooling::sac::{analyze, to_json};
use clap::Parser;

#[derive(Parser)]
struct Options {
    /// Crate directory containing `src/lib.rs`.
    #[arg(default_value = ".")]
    path: PathBuf,
}

fn main() -> ExitCode {
    let opts = Options::parse();
    match analyze(&opts.path) {
        Ok(report) => match to_json(&report) {
            Ok(text) => {
                println!("{text}");
                ExitCode::SUCCESS
            }
            Err(err) => {
                eprintln!("modgraph: {err}");
                ExitCode::FAILURE
            }
        },
        Err(err) => {
            eprintln!("modgraph: {err}");
            ExitCode::FAILURE
        }
    }
}
