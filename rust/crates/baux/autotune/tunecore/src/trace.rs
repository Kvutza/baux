//! Autotune trace sink: appends candidate evaluations as JSONL records to
//! `$BAUX_TRACE_PATH` when set (no-op otherwise). Isolated IO adapter — the
//! pure tuner engine only calls [`record`]; filesystem/env access stays here.

/// Append one candidate evaluation (tag, action, outcome, log-score) as a
/// single JSON line. Records are the training corpus for learned cost
/// models (TenSet-style).
pub fn record(tag: &str, action: &[f64], outcome: &str, log_score: f64) {
    let Ok(path) = std::env::var("BAUX_TRACE_PATH") else {
        return;
    };
    record_to(&path, tag, action, outcome, log_score);
}

/// Append one record to an explicit `path` (testable core of [`record`]).
pub fn record_to(path: &str, tag: &str, action: &[f64], outcome: &str, log_score: f64) {
    let record = baux::artifact::json::json!({
        "tag": tag,
        "action": action,
        "outcome": outcome,
        "log": log_score,
    });
    if let Ok(mut f) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
    {
        let _ = baux::artifact::json::write_line(&mut f, &record);
    }
}

/// Append a rich TenSet-style cost-model record when `$BAUX_TRACE_PATH` is set.
#[allow(clippy::too_many_arguments)]
pub fn record_meta(
    hw: &str,
    key: &str,
    family: &str,
    regs: u32,
    smem: u32,
    spills: u32,
    p50_ns: f64,
    floor_ns: f64,
    eff: f64,
) {
    let Ok(path) = std::env::var("BAUX_TRACE_PATH") else {
        return;
    };
    let rec = baux::artifact::json::json!({
        "hw": hw,
        "key": key,
        "family": family,
        "regs": regs,
        "smem": smem,
        "spills": spills,
        "p50_ns": p50_ns,
        "floor_ns": floor_ns,
        "eff": eff,
    });
    if let Ok(mut f) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
    {
        let _ = baux::artifact::json::write_line(&mut f, &rec);
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn trace_writes() {
        let path =
            std::env::temp_dir().join(format!("baux-trace-test-{}.jsonl", std::process::id()));
        let path = path.to_string_lossy().into_owned();
        let _ = std::fs::remove_file(&path);
        super::record_to(&path, "tops_m32", &[0.25, 0.75], "promoted", 1.5);
        super::record_to(&path, "tops_m32", &[0.25, 0.75], "reject", 2.5);
        let text = std::fs::read_to_string(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.len(), 2, "{text}");
        for (line, outcome) in lines.iter().zip(["promoted", "reject"]) {
            let v: baux::artifact::json::Value = baux::artifact::json::from_str(line).unwrap();
            assert_eq!(v["tag"].as_str(), Some("tops_m32"));
            assert_eq!(v["outcome"].as_str(), Some(outcome));
            assert_eq!(v["action"].as_seq().map(|s| s.len()), Some(2));
            assert!(v["log"].as_f64().is_some());
        }
    }
}
