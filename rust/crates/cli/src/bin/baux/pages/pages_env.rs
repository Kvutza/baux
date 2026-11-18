use std::fs;
use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Instant;

use baux::artifact::blake3::hash_hex;
use baux::artifact::runs;

use crate::experiment::julia::worker::julia_bin;

fn daemon_sock(root: &Path) -> PathBuf {
    let tag = &hash_hex(root.as_os_str().as_encoded_bytes())[..10];
    std::env::temp_dir().join(format!("baux_jl_{tag}_fuse.sock"))
}

#[cfg(unix)]
fn daemon_req(sock: &Path, msg: &str) -> Result<String, String> {
    use std::os::unix::net::UnixStream;
    let mut stream =
        UnixStream::connect(sock).map_err(|e| format!("connect {}: {e}", sock.display()))?;
    stream
        .write_all(msg.as_bytes())
        .map_err(|e| e.to_string())?;
    stream.flush().map_err(|e| e.to_string())?;
    let mut reader = std::io::BufReader::new(stream);
    let mut line = String::new();
    reader.read_line(&mut line).map_err(|e| e.to_string())?;
    Ok(line)
}

#[cfg(not(unix))]
fn daemon_req(_sock: &Path, _msg: &str) -> Result<String, String> {
    Err("unix socket required".into())
}

fn spawn_daemon(root: &Path) -> Result<PathBuf, String> {
    let sock = daemon_sock(root);
    let proj = root.join("evals/fuse");
    let log_dir = root.join(".cache/baux/shm");
    fs::create_dir_all(&log_dir).map_err(|e| e.to_string())?;
    let log_path = log_dir.join("julia_fuse_daemon.log");
    let log_file = fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&log_path)
        .map_err(|e| format!("open daemon log {}: {e}", log_path.display()))?;

    let mut cmd = Command::new(julia_bin());
    cmd.args(["--startup-file=no", "--threads=auto", "-O1"]);
    cmd.arg(format!("--project={}", proj.display()))
        .arg(proj.join("worker.jl"))
        .arg("--daemon")
        .arg(&sock)
        .current_dir(root)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::from(log_file));
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        cmd.process_group(0);
    }
    let mut child = cmd
        .spawn()
        .map_err(|e| format!("spawn julia daemon {}: {e}", proj.display()))?;

    let deadline = Instant::now() + std::time::Duration::from_secs(240);
    while Instant::now() < deadline {
        if let Ok(Some(status)) = child.try_wait() {
            let tail = fs::read_to_string(&log_path).unwrap_or_default();
            return Err(format!("julia daemon exited with {status}: {tail}"));
        }
        if let Ok(pong) = daemon_req(&sock, "PING\n")
            && pong.trim() == "PONG"
        {
            return Ok(sock);
        }
        std::thread::sleep(std::time::Duration::from_millis(80));
    }
    Err(format!(
        "timed out waiting for julia daemon {}",
        sock.display()
    ))
}

fn is_fresh(target: &Path, deps: &[PathBuf]) -> bool {
    let Ok(meta) = fs::metadata(target) else {
        return false;
    };
    if meta.len() < 256 {
        return false;
    }
    let Ok(t_mod) = meta.modified() else {
        return false;
    };
    for d in deps {
        if let Ok(dm) = fs::metadata(d).and_then(|m| m.modified())
            && dm > t_mod
        {
            return false;
        }
    }
    true
}

fn export_env(root: &Path) -> Result<String, String> {
    let cache_dir = root.join(".cache/baux");
    fs::create_dir_all(&cache_dir).map_err(|e| e.to_string())?;
    let out_path = cache_dir.join("fuse_env.json");
    let proj = root.join("evals/fuse");
    let deps = [proj.join("worker.jl"), root.join("evals/julia/shm_ipc.jl")];
    if is_fresh(&out_path, &deps) {
        return fs::read_to_string(&out_path).map_err(|e| e.to_string());
    }

    let label = "FUSE.jl 1.2.1";
    println!("o|pages: exporting 3D CAD & PDE environment via {label} daemon...");

    let sock = daemon_sock(root);
    let mut exported = false;
    if let Ok(pong) = daemon_req(&sock, "PING\n")
        && pong.trim() == "PONG"
    {
        let req = format!("ENV\t{}\n", out_path.display());
        if let Ok(rep) = daemon_req(&sock, &req) {
            if rep.trim() == "OK" && out_path.is_file() {
                exported = true;
            } else {
                let _ = daemon_req(&sock, "SHUTDOWN\n");
                std::thread::sleep(std::time::Duration::from_millis(120));
            }
        }
    }

    if !exported {
        let live_sock = spawn_daemon(root)?;
        let req = format!("ENV\t{}\n", out_path.display());
        let rep = daemon_req(&live_sock, &req)?;
        if rep.trim() != "OK" {
            return Err(format!("{label} ENV export failed: {rep}"));
        }
    }

    let raw = fs::read_to_string(&out_path).map_err(|e| e.to_string())?;
    if raw.contains("/Users/") || raw.contains("/home/runner/") {
        return Err(format!("{label} environment JSON leaked host path"));
    }
    Ok(raw)
}

fn json_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push(' '),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

pub(super) fn env_json(root: &Path) -> Result<String, String> {
    let fuse = export_env(root)?;

    let records = runs::history(
        root,
        &runs::Query {
            limit: 128,
            ..Default::default()
        },
    )
    .unwrap_or_default();

    let mut run_items = Vec::new();
    for r in records {
        if r.task.to_ascii_lowercase().contains("ocean")
            || r.model.to_ascii_lowercase().contains("ocean")
        {
            continue;
        }
        let meas_json =
            baux::artifact::json::to_string(&r.measurements).unwrap_or_else(|_| "{}".to_string());
        if meas_json.to_ascii_lowercase().contains("ocean") {
            continue;
        }
        let meas_clean = if meas_json.contains("/Users/") || meas_json.contains("/home/runner/") {
            "{}".to_string()
        } else {
            meas_json
        };
        run_items.push(format!(
            "{{\"id\":{},\"task\":{},\"model\":{},\"optimizer\":{},\"started\":{},\"status\":{},\"metrics\":{}}}",
            json_str(&r.id),
            json_str(&r.task),
            json_str(&r.model),
            json_str(&r.optimizer),
            r.started,
            json_str(&format!("{:?}", r.status)),
            meas_clean
        ));
        if run_items.len() >= 32 {
            break;
        }
    }

    Ok(format!(
        "{{\"fuse\":{},\"runs\":[{}]}}",
        fuse.trim(),
        run_items.join(",")
    ))
}
