use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Mutex, OnceLock};

use baux::artifact::json::{self, Map, Value, json};

const KERNEL_FIG: &str = include_str!("kernel_fig.py");
const KERNEL_STATE: &str = include_str!("kernel_state.py");
const KERNEL_WORKER: &str = include_str!("kernel.py");

fn kernel_script() -> String {
    let fig = json::to_string(&Value::from(KERNEL_FIG)).unwrap_or_else(|_| "\"\"".to_string());
    let state = json::to_string(&Value::from(KERNEL_STATE)).unwrap_or_else(|_| "\"\"".to_string());
    format!(
        "import sys as _s, types as _t\n\
         for _n, _c in (('kernel_fig', {fig}), ('kernel_state', {state})):\n\
         \x20   _m = _t.ModuleType(_n); _s.modules[_n] = _m; exec(compile(_c, _n + '.py', 'exec'), _m.__dict__)\n\
         del _s, _t, _n, _c, _m\n\
         {KERNEL_WORKER}"
    )
}

#[cfg(unix)]
const SIGINT_NUM: i32 = 2;
#[cfg(unix)]
const SIGKILL_NUM: i32 = 9;

#[cfg(unix)]
fn send_signal(pid: u32, sig: i32) -> bool {
    unsafe extern "C" {
        fn kill(pid: i32, sig: i32) -> i32;
    }
    if pid == 0 || pid > i32::MAX as u32 {
        return false;
    }
    unsafe { kill(pid as i32, sig) == 0 }
}

#[cfg(not(unix))]
fn send_signal(_pid: u32, _sig: i32) -> bool {
    false
}

struct NativeKernelProc {
    child: Child,
    stdin: BufWriter<ChildStdin>,
    stdout: BufReader<ChildStdout>,
    python_label: String,
}

struct NativeKernelHub {
    io: Mutex<Option<NativeKernelProc>>,
    active_pid: AtomicU32,
    cached_meta: Mutex<Option<(String, Value)>>,
}

static KERNEL_HUB: OnceLock<NativeKernelHub> = OnceLock::new();

fn kernel_hub() -> &'static NativeKernelHub {
    KERNEL_HUB.get_or_init(|| NativeKernelHub {
        io: Mutex::new(None),
        active_pid: AtomicU32::new(0),
        cached_meta: Mutex::new(None),
    })
}

fn native_python(root: &Path) -> (PathBuf, String, Vec<PathBuf>) {
    let candidates = [
        (
            root.join(".pixi/envs/baux/bin/python"),
            ".pixi/envs/baux/bin/python",
        ),
        (root.join(".venv/bin/python"), ".venv/bin/python"),
    ];
    let mut exe = PathBuf::from("python3");
    let mut label = "python3".to_string();
    for (cand, cand_lbl) in candidates {
        if cand.is_file() {
            exe = cand;
            label = cand_lbl.to_string();
            break;
        }
    }

    let mut py_paths = Vec::new();
    let wheel_site = root.join(".cache/baux/wheel-site");
    if wheel_site.join("baux").is_dir() {
        py_paths.push(wheel_site);
    }
    let py_src = root.join("python");
    if py_src.is_dir() {
        py_paths.push(py_src);
    }
    (exe, label, py_paths)
}

fn spawn_kernel(root: &Path) -> Result<NativeKernelProc, String> {
    let (exe, python_label, py_paths) = native_python(root);
    let mut cmd = Command::new(&exe);
    let script = kernel_script();
    cmd.args(["-u", "-c", &script])
        .current_dir(root)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .env(
            "BAUX_HAS_TUNE",
            if root.join("baux").is_file() {
                "1"
            } else {
                "0"
            },
        );

    let mut full_py_paths = py_paths;
    if let Some(existing) = std::env::var_os("PYTHONPATH") {
        full_py_paths.extend(std::env::split_paths(&existing));
    }
    if let Ok(joined) = std::env::join_paths(&full_py_paths) {
        cmd.env("PYTHONPATH", joined);
    }

    let mut child = cmd
        .spawn()
        .map_err(|e| format!("spawn {python_label}: {e}"))?;
    let stdin = child
        .stdin
        .take()
        .ok_or_else(|| "native kernel missing stdin pipe".to_string())?;
    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| "native kernel missing stdout pipe".to_string())?;
    Ok(NativeKernelProc {
        child,
        stdin: BufWriter::new(stdin),
        stdout: BufReader::new(stdout),
        python_label,
    })
}

pub(super) fn kernel_roundtrip(root: &Path, req: &Value) -> Result<(String, Value), String> {
    let hub = kernel_hub();
    let mut guard = hub
        .io
        .lock()
        .map_err(|_| "native kernel lock poisoned".to_string())?;

    if let Some(proc_ref) = guard.as_mut() {
        let dead = matches!(proc_ref.child.try_wait(), Ok(Some(_)) | Err(_));
        if dead {
            hub.active_pid.store(0, Ordering::Release);
            *guard = None;
        }
    }

    if guard.is_none() {
        let spawned = spawn_kernel(root)?;
        hub.active_pid.store(spawned.child.id(), Ordering::Release);
        *guard = Some(spawned);
    }

    let line = json::to_string(req).map_err(|e| e.to_string())?;
    let mut resp_line = String::new();
    let io_result: Result<Option<String>, String> = {
        let proc_ref = guard
            .as_mut()
            .ok_or_else(|| "failed to acquire native kernel".to_string())?;
        if let Err(e) = proc_ref
            .stdin
            .write_all(line.as_bytes())
            .and_then(|_| proc_ref.stdin.write_all(b"\n"))
            .and_then(|_| proc_ref.stdin.flush())
        {
            Err(format!("kernel write error: {e}"))
        } else {
            match proc_ref.stdout.read_line(&mut resp_line) {
                Err(e) => Err(format!("kernel read error: {e}")),
                Ok(0) => {
                    let _ = proc_ref.child.wait();
                    Ok(None)
                }
                Ok(_) => Ok(Some(proc_ref.python_label.clone())),
            }
        }
    };
    let py_label = match io_result {
        Ok(Some(label)) => label,
        Ok(None) => {
            hub.active_pid.store(0, Ordering::Release);
            *guard = None;
            return Err("native kernel exited cleanly or was force-terminated".to_string());
        }
        Err(msg) => {
            hub.active_pid.store(0, Ordering::Release);
            *guard = None;
            return Err(msg);
        }
    };
    let parsed: Value = json::from_str(resp_line.trim())
        .map_err(|e| format!("invalid JSON from native kernel: {e}"))?;
    Ok((py_label, parsed))
}

pub(super) fn kernel_status(root: &Path) -> String {
    let hub = kernel_hub();
    match hub.io.try_lock() {
        Ok(guard) => {
            drop(guard);
            match kernel_roundtrip(root, &json!({ "op": "status" })) {
                Ok((py_label, val)) => {
                    let caps = val
                        .get("capabilities")
                        .cloned()
                        .unwrap_or_else(|| Value::from(Map::new()));
                    if let Ok(mut meta) = hub.cached_meta.lock() {
                        *meta = Some((py_label.clone(), caps.clone()));
                    }
                    let pid = hub.active_pid.load(Ordering::Acquire);
                    json::to_string(&json!({
                        "ok": true,
                        "available": true,
                        "mode": "local_native",
                        "alive": pid != 0,
                        "running": false,
                        "pid": pid,
                        "python": py_label,
                        "capabilities": caps,
                    }))
                    .unwrap_or_else(|_| "{}".to_string())
                }
                Err(err) => json::to_string(&json!({
                    "ok": false,
                    "available": false,
                    "mode": "local_native",
                    "alive": false,
                    "running": false,
                    "pid": 0,
                    "error": err,
                }))
                .unwrap_or_else(|_| "{\"ok\":false,\"available\":false}".to_string()),
            }
        }
        Err(_) => {
            let pid = hub.active_pid.load(Ordering::Acquire);
            let (py_label, caps) = hub
                .cached_meta
                .lock()
                .ok()
                .and_then(|m| m.clone())
                .unwrap_or_else(|| ("python3".to_string(), Value::from(Map::new())));
            json::to_string(&json!({
                "ok": true,
                "available": true,
                "mode": "local_native",
                "alive": pid != 0,
                "running": true,
                "pid": pid,
                "python": py_label,
                "capabilities": caps,
            }))
            .unwrap_or_else(|_| "{}".to_string())
        }
    }
}

pub(super) fn kernel_interrupt(force: bool) -> String {
    let hub = kernel_hub();
    let pid = hub.active_pid.load(Ordering::Acquire);
    let sig = if force {
        #[cfg(unix)]
        {
            SIGKILL_NUM
        }
        #[cfg(not(unix))]
        {
            0
        }
    } else {
        #[cfg(unix)]
        {
            SIGINT_NUM
        }
        #[cfg(not(unix))]
        {
            0
        }
    };
    let signaled = if pid != 0 {
        send_signal(pid, sig)
    } else {
        false
    };
    if force && signaled {
        hub.active_pid.store(0, Ordering::Release);
    }
    json::to_string(&json!({
        "ok": true,
        "signaled": signaled,
        "force": force,
        "pid": pid,
        "mode": "local_native",
    }))
    .unwrap_or_else(|_| "{\"ok\":true}".to_string())
}

pub(super) fn kernel_reset(root: &Path, restart: bool) -> String {
    if restart {
        let hub = kernel_hub();
        let pid = hub.active_pid.load(Ordering::Acquire);
        if pid != 0 {
            #[cfg(unix)]
            let _ = send_signal(pid, SIGKILL_NUM);
            hub.active_pid.store(0, Ordering::Release);
        }
        if let Ok(mut guard) = hub.io.lock()
            && let Some(mut proc_ref) = guard.take()
        {
            let _ = proc_ref.child.kill();
            let _ = proc_ref.child.wait();
        }
    }

    match kernel_roundtrip(root, &json!({ "op": "reset" })) {
        Ok((_, val)) => json::to_string(&val).unwrap_or_else(|_| "{\"ok\":true}".to_string()),
        Err(err) => json::to_string(&json!({
            "ok": false,
            "stderr": err,
            "mode": "local_native",
        }))
        .unwrap_or_else(|_| "{\"ok\":false}".to_string()),
    }
}
