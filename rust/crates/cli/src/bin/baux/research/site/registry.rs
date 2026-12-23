use crate::research::site::{AeneasRecord, DeclRecord, LeanModuleRecord, LlbcRecord, shared_path};
use crate::site_aeneas::normalize_key;
use baux::artifact::json::{Map, Value};
use baux::artifact::wire_json;
fn canon_sym(sym: &str) -> String {
    let Some(rest) = sym.strip_prefix("rust-analyzer cargo ") else {
        return sym.to_owned();
    };
    let mut parts = rest.splitn(3, ' ');
    let (Some(pkg), Some(_ver), Some(tail)) = (parts.next(), parts.next(), parts.next()) else {
        return sym.to_owned();
    };
    let clean = tail
        .strip_prefix("lib/")
        .or_else(|| tail.strip_prefix("_rust/"))
        .unwrap_or(tail);
    format!("rust-analyzer cargo {pkg} * {clean}")
}
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

fn source_snippet(
    src_root: &Path,
    fallback_root: &Path,
    rel_file: &str,
    line_num: usize,
    max_lines: usize,
) -> (usize, String) {
    let p1 = src_root.join(rel_file);
    let text =
        fs::read_to_string(&p1).or_else(|_| fs::read_to_string(fallback_root.join(rel_file)));
    let Ok(text) = text else {
        return (1, format!("// Source file {rel_file} (line {line_num})"));
    };
    let lines: Vec<&str> = text.lines().collect();
    let start = line_num.saturating_sub(1).min(lines.len());
    let end = (start + max_lines).min(lines.len());
    (
        start + 1,
        lines[start..end].join("\n").trim_end().to_owned(),
    )
}

fn decl_tail(
    modules: &[LeanModuleRecord],
    default_module: &str,
    last_part: &str,
) -> Option<String> {
    let dotted = format!(".{last_part}");
    for m in modules {
        if m.module != default_module
            && m.declarations
                .iter()
                .any(|d| d.name == last_part || d.name.ends_with(&dotted))
        {
            return Some(m.module.clone());
        }
    }
    None
}

fn symbol_module(rhs_expr: &str, modules: &[LeanModuleRecord], default_module: &str) -> String {
    let rhs = rhs_expr.trim();
    if rhs.is_empty() || rhs == "rfl" {
        return default_module.to_owned();
    }
    let head: String = rhs
        .chars()
        .take_while(|c| c.is_alphanumeric() || matches!(*c, '_' | '.' | '\''))
        .collect();
    if head.is_empty() {
        return default_module.to_owned();
    }
    let parts: Vec<&str> = head.split('.').collect();
    for m in modules {
        if parts.contains(&m.short.as_str()) {
            return m.module.clone();
        }
    }
    if let Some(&last_part) = parts.last()
        && let Some(found) = decl_tail(modules, default_module, last_part)
    {
        return found;
    }
    default_module.to_owned()
}

fn next_quoted(s: &str) -> Option<(String, &str)> {
    let s = s.trim_start();
    if !s.starts_with('"') {
        return None;
    }
    let mut out = String::new();
    let mut chars = s[1..].char_indices();
    while let Some((i, ch)) = chars.next() {
        if ch == '\\' {
            if let Some((_, esc)) = chars.next() {
                out.push(esc);
            }
        } else if ch == '"' {
            return Some((out, &s[1 + i + 1..]));
        } else {
            out.push(ch);
        }
    }
    None
}

struct RegEntry {
    canon_id: String,
    func_name: String,
    lean_def: String,
    lean_thm: String,
}

fn parse_entry(line: &str) -> Option<RegEntry> {
    let after = line.trim().strip_prefix("mkEntry ")?;
    let (canon_id, r1) = next_quoted(after)?;
    let (_file, r2) = next_quoted(r1)?;
    let (func_name, r3) = next_quoted(r2)?;
    let (lean_def, r4) = next_quoted(r3)?;
    let (lean_thm, _) = next_quoted(r4)?;
    Some(RegEntry {
        canon_id,
        func_name,
        lean_def,
        lean_thm,
    })
}

fn insert_symbol(registry_symbols: &mut Map, sym: &str, sym_lookup: &BTreeMap<String, DeclRecord>) {
    if registry_symbols.contains_key(sym) {
        return;
    }
    if let Some(d) = sym_lookup.get(sym) {
        registry_symbols.insert(
            sym.to_owned(),
            wire_json!({
                "kind": d.kind,
                "name": d.name,
                "module": d.module,
                "file": d.file,
                "line": d.line,
                "end_line": d.end_line,
                "doc": d.doc,
                "code": d.code,
            }),
        );
    }
}

fn load_entries(
    root: &Path,
    sym_lookup: &BTreeMap<String, DeclRecord>,
) -> Result<(BTreeMap<String, RegEntry>, Map), String> {
    let reg_path = root.join("research/lean/BauxResearch/Semantics/Registry.lean");
    // The upstream proof registry was retired with the ENN drop; a missing
    // file simply means zero registered entries.
    let reg_text = fs::read_to_string(&reg_path).unwrap_or_default();
    let mut reg_entries: BTreeMap<String, RegEntry> = BTreeMap::new();
    let mut registry_symbols = Map::new();
    for line in reg_text.lines() {
        if let Some(entry) = parse_entry(line) {
            insert_symbol(&mut registry_symbols, &entry.lean_def, sym_lookup);
            insert_symbol(&mut registry_symbols, &entry.lean_thm, sym_lookup);
            reg_entries.insert(entry.canon_id.clone(), entry);
        }
    }
    Ok((reg_entries, registry_symbols))
}

fn match_llbc(
    file: &str,
    line: usize,
    short_func: &str,
    last_two: &str,
    llbc_map: &BTreeMap<String, LlbcRecord>,
) -> Value {
    let candidates = [
        format!("{file}:{line}"),
        format!("{file}:{}", line.saturating_sub(1)),
        format!("{file}:{}", line + 1),
        format!("{file}::{short_func}"),
        last_two.to_owned(),
        short_func.to_owned(),
    ];
    for ck in &candidates {
        if let Some(rec) = llbc_map.get(ck) {
            return wire_json!({
                "crate": rec.crate_name,
                "llbc_file": format!("{}.llbc", rec.crate_name),
                "llbc_name": rec.full_ident,
                "def_id": rec.def_id,
                "opacity": rec.opacity,
                "file": rec.file,
                "span": rec.span,
                "beg_line": rec.beg_line,
                "end_line": rec.end_line,
                "inputs": rec.arg_count,
                "locals": rec.locals_count,
                "statements": rec.statements_count,
                "named_locals": rec.named_locals,
                "sig": rec.sig,
                "snippet": rec.snippet,
            });
        }
    }
    Value::null()
}

fn impl_key(func_id: &str, short_func: &str) -> Option<String> {
    let ipos = func_id.find("impl#[")?;
    let after = &func_id[ipos + 6..];
    let cpos = after.find(']')?;
    let impl_ty = after[..cpos]
        .rsplit(',')
        .next()
        .unwrap_or(&after[..cpos])
        .trim();
    (!impl_ty.is_empty()).then(|| format!("impl::{impl_ty}::{short_func}"))
}

fn match_aeneas(
    file: &str,
    line: usize,
    func_id: &str,
    short_func: &str,
    last_two: &str,
    aeneas_map: &BTreeMap<String, AeneasRecord>,
) -> Value {
    let file_stem = Path::new(file)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("");
    let mut candidates = vec![
        format!("span::{file}:{line}::{short_func}"),
        format!("span::{file}:{}::{short_func}", line.saturating_sub(1)),
        format!("span::{file}:{}::{short_func}", line + 1),
    ];
    if let Some(key) = impl_key(func_id, short_func) {
        candidates.push(key);
    } else {
        candidates.push(format!("free::{file_stem}::{short_func}"));
        candidates.push(format!("free::{last_two}"));
    }
    for ak in &candidates {
        if let Some(arec) = aeneas_map.get(ak) {
            return wire_json!({
                "lean_name": arec.lean_name,
                "file": arec.file,
                "rust_item": arec.rust_item,
                "span": arec.span,
                "code": arec.code,
            });
        }
    }
    Value::null()
}

fn classify_crate(file: &str) -> &'static str {
    if file.starts_with("rust/crates/bpann") || file.starts_with("crates/enn-core") {
        "bpann"
    } else if file.starts_with("rust/crates/enn-py") || file.starts_with("crates/enn-py") {
        "ennbo-py"
    } else if file.starts_with("rust/crates/ennbo") || file.starts_with("crates/enn-optimize") {
        "ennbo"
    } else if file.starts_with("src/enn/turbo") {
        "enn.turbo"
    } else if file.starts_with("src/enn/enn") {
        "enn.enn"
    } else {
        "enn"
    }
}

fn match_ir(
    language: &str,
    file: &str,
    line: usize,
    func_id: &str,
    name: &str,
    aeneas_map: &BTreeMap<String, AeneasRecord>,
    llbc_map: &BTreeMap<String, LlbcRecord>,
) -> (Value, Value) {
    if language != "rust" {
        return (Value::null(), Value::null());
    }
    let short_func = name.rsplit("::").next().unwrap_or(name);
    let norm_name = normalize_key(name);
    let norm_segs: Vec<&str> = norm_name.split("::").filter(|s| !s.is_empty()).collect();
    let last_two = if norm_segs.len() >= 2 {
        format!(
            "{}::{}",
            norm_segs[norm_segs.len() - 2],
            norm_segs[norm_segs.len() - 1]
        )
    } else {
        norm_name
    };
    let llbc_val = match_llbc(file, line, short_func, &last_two, llbc_map);
    let aeneas_val = match_aeneas(file, line, func_id, short_func, &last_two, aeneas_map);
    (llbc_val, aeneas_val)
}

struct RegistryCtx<'a> {
    src_root: &'a Path,
    fallback_root: &'a Path,
    modules: &'a [LeanModuleRecord],
    aeneas_map: &'a BTreeMap<String, AeneasRecord>,
    llbc_map: &'a BTreeMap<String, LlbcRecord>,
    sym_lookup: &'a BTreeMap<String, DeclRecord>,
}

fn resolve_syms(
    reg_entry: Option<&RegEntry>,
    ctx: &RegistryCtx<'_>,
) -> (String, String, String, String) {
    let Some(r) = reg_entry else {
        return (String::new(), String::new(), String::new(), String::new());
    };
    let (def_sym, thm_sym) = (r.lean_def.clone(), r.lean_thm.clone());
    let thm_mod = ctx
        .sym_lookup
        .get(&thm_sym)
        .map(|d| d.module.clone())
        .unwrap_or_else(|| symbol_module(&thm_sym, ctx.modules, "BauxResearch.Semantics.Registry"));
    let def_mod = ctx
        .sym_lookup
        .get(&def_sym)
        .map(|d| d.module.clone())
        .unwrap_or_else(|| symbol_module(&def_sym, ctx.modules, &thm_mod));
    (def_sym, thm_sym, thm_mod, def_mod)
}

fn build_func(
    idx: usize,
    func_val: &Value,
    reg_entries: &BTreeMap<String, RegEntry>,
    ctx: &RegistryCtx<'_>,
) -> (Option<String>, Value) {
    let file = func_val
        .get("file")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_owned();
    let line = func_val.get("line").and_then(|v| v.as_u64()).unwrap_or(1) as usize;
    let func_id = func_val
        .get("id")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_owned();
    let cid = func_val
        .get("canon_id")
        .and_then(|v| v.as_str())
        .map(str::to_owned)
        .unwrap_or_else(|| canon_sym(&func_id));
    let reg_entry = reg_entries.get(&cid);
    let name = func_val
        .get("name")
        .and_then(|v| v.as_str())
        .map(str::to_owned)
        .or_else(|| reg_entry.map(|r| r.func_name.clone()))
        .unwrap_or_default();
    let language = func_val
        .get("language")
        .and_then(|v| v.as_str())
        .unwrap_or(if file.ends_with(".py") {
            "python"
        } else {
            "rust"
        })
        .to_owned();
    let tier = func_val
        .get("tier")
        .and_then(|v| v.as_str())
        .unwrap_or(if reg_entry.is_some() {
            "kernel_proved"
        } else if language == "rust" {
            "llbc_verified"
        } else {
            "ast_verified"
        })
        .to_owned();
    let depth = func_val.get("depth").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
    let root_val = func_val
        .get("root")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_owned();

    let (def_sym, thm_sym, thm_mod, def_mod) = resolve_syms(reg_entry, ctx);
    let (src_start, src_code) = source_snippet(ctx.src_root, ctx.fallback_root, &file, line, 22);
    let (llbc_val, aeneas_val) = match_ir(
        &language,
        &file,
        line,
        &func_id,
        &name,
        ctx.aeneas_map,
        ctx.llbc_map,
    );
    let proved_mod = (!thm_mod.is_empty()).then(|| thm_mod.clone());
    let val = wire_json!({
        "idx": idx,
        "id": func_id,
        "canon_id": cid,
        "tier": tier,
        "name": name,
        "file": file,
        "line": line,
        "language": language,
        "crate": classify_crate(&file),
        "depth": depth,
        "root": root_val,
        "src_start": src_start,
        "src_code": src_code,
        "llbc": llbc_val,
        "aeneas": aeneas_val,
        "lean_def": def_sym,
        "lean_thm": thm_sym,
        "lean_thm_module": thm_mod,
        "lean_def_module": def_mod,
    });
    (proved_mod, val)
}

pub(crate) fn extract_registry(
    root: &Path,
    modules: &mut [LeanModuleRecord],
    aeneas_map: &BTreeMap<String, AeneasRecord>,
    llbc_map: &BTreeMap<String, LlbcRecord>,
    sym_lookup: &BTreeMap<String, DeclRecord>,
) -> Result<(Vec<Value>, Map), String> {
    let cov_path = root.join("research/upstream/coverage_manifest.toml");
    // The upstream coverage manifest was retired with ENN support; a
    // missing file simply means zero upstream functions in the portal.
    let cov_json: Value = match fs::read(&cov_path) {
        Ok(bytes) if !bytes.is_empty() => baux::artifact::toml::from_slice(&bytes)
            .map_err(|e| format!("invalid TOML in {}: {e}", cov_path.display()))?,
        _ => baux::artifact::json::from_str("null").map_err(|e| e.to_string())?,
    };
    let prim_tree = cov_json
        .get("identity")
        .and_then(|i| i.get("tree"))
        .and_then(|t| t.as_str())
        .unwrap_or("");
    let src_root = shared_path(root, &format!(".cache/baux/upstream/trees/{prim_tree}"));
    let fallback_root = shared_path(root, ".cache/baux/upstream/enn");
    let cov_functions: Vec<Value> = cov_json
        .get("reachable_functions")
        .or_else(|| cov_json.get("functions"))
        .and_then(|v| v.as_seq())
        .map(|s| s.to_vec())
        .unwrap_or_default();

    let (reg_entries, registry_symbols) = load_entries(root, sym_lookup)?;
    let mut mod_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut functions_out: Vec<Value> = Vec::with_capacity(cov_functions.len());
    let ctx = RegistryCtx {
        src_root: &src_root,
        fallback_root: &fallback_root,
        modules,
        aeneas_map,
        llbc_map,
        sym_lookup,
    };

    for (idx, fval) in cov_functions.iter().enumerate() {
        let (proved_mod, func_json) = build_func(idx, fval, &reg_entries, &ctx);
        if let Some(mname) = proved_mod {
            *mod_counts.entry(mname).or_insert(0) += 1;
        }
        functions_out.push(func_json);
    }

    for m in modules.iter_mut() {
        m.proved_registry_count = *mod_counts.get(&m.module).unwrap_or(&0);
        if m.module == "BauxResearch.Semantics.Registry" {
            m.proved_registry_count = reg_entries.len();
        }
    }
    Ok((functions_out, registry_symbols))
}
