fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let res = match args.first().map(String::as_str) {
        Some("tile-audit") => cuda::tile_exec::run_audit(&args[1..]),
        Some("tile-parity") => cuda::tile_exec::run_parity(&args[1..]),
        Some("tile-tune") => cuda::tile_tune::run_tune(&args[1..]),
        Some("mhc-profile") => cuda::tile_exec::mhc_profile(&args[1..]),
        Some("ir-train") => cuda::tile_exec::run_ir_train(&args[1..]),
        _ => Err(String::from(
            "usage: baux-tile <tile-audit|tile-parity|tile-tune|mhc-profile|ir-train> [args...]",
        )),
    };
    if let Err(err) = res {
        eprintln!("{err}");
        std::process::exit(1);
    }
}
