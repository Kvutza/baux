//! Module graph analysis feeding sac seed and plan.
//!
//! Resolves top-level module edges that path-only tools miss:
//! `super::`, `self::`, the `crate as <alias>` self-alias, and
//! glob re-exports, using the span-free tokens from `lex`.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use deser::Serialize;

use super::lex::{TokKind, tokenize};
use super::parse::parse_source;
use super::types::{FLAG_CFGTEST, FLAG_TEST, ItemKind, ItemVis};

/// Per top-level module inventory and resolved outgoing edges.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct ModInfo {
    pub name: String,
    pub loc: usize,
    pub testloc: usize,
    pub files: usize,
    pub layer: i32,
    pub edges: Vec<EdgeInfo>,
    pub statics: Vec<String>,
    pub crateitems: Vec<String>,
    pub globs: usize,
}

/// Weighted edge from one top-level module to another.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct EdgeInfo {
    pub target: String,
    pub refs: usize,
}

/// One proposed crate: same-layer modules packed under the LOC ceiling.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct GroupInfo {
    pub name: String,
    pub loc: usize,
    pub modules: Vec<String>,
}

/// A `pub(crate)` item used from another top-level module.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct CrossInfo {
    pub owner: String,
    pub item: String,
    pub usedby: String,
}

/// Whole-crate module graph report.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct GraphReport {
    pub crate_name: String,
    pub alias: String,
    pub modules: Vec<ModInfo>,
    pub cycles: Vec<String>,
    pub groups: Vec<GroupInfo>,
    pub crossings: Vec<CrossInfo>,
    pub subs: Vec<GraphReport>,
}

/// Proposed-crate LOC ceiling (lib + test lines combined).
pub const MAXLOC: usize = 5000;

fn isident(tok: &super::lex::Token, text: &str) -> bool {
    tok.kind == TokKind::Ident && tok.text == text
}

/// Read the self-alias (`pub use crate as <alias>`) from lib tokens.
fn findalias(tokens: &[super::lex::Token]) -> String {
    for w in tokens.windows(5) {
        if isident(&w[0], "pub")
            && isident(&w[1], "use")
            && isident(&w[2], "crate")
            && isident(&w[3], "as")
            && w[4].kind == TokKind::Ident
        {
            return w[4].text.clone();
        }
    }
    String::new()
}

/// Top-level `mod <name>` declarations at brace depth zero.
fn topmods(tokens: &[super::lex::Token]) -> Vec<String> {
    let mut depth: i32 = 0;
    let mut out = Vec::new();
    for (i, tok) in tokens.iter().enumerate() {
        if tok.kind == TokKind::Punct && tok.text == "{" {
            depth += 1;
        } else if tok.kind == TokKind::Punct && tok.text == "}" {
            depth -= 1;
        } else if depth == 0 && isident(tok, "mod") {
            if let Some(next) = tokens.get(i + 1) {
                if next.kind == TokKind::Ident && !out.contains(&next.text) {
                    out.push(next.text.clone());
                }
            }
        }
    }
    out
}

fn collectfiles(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collectfiles(&path, out);
        } else if path.extension().is_some_and(|e| e == "rs") {
            out.push(path);
        }
    }
}

/// Files belonging to one top-level module (root file plus its directory).
fn modfiles(src: &Path, name: &str) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let single = src.join(format!("{name}.rs"));
    if single.is_file() {
        out.push(single);
    }
    let sub = src.join(name);
    if sub.is_dir() {
        collectfiles(&sub, &mut out);
    }
    out
}

fn istestfile(path: &Path) -> bool {
    let text = path.to_string_lossy();
    text.contains("tests.rs")
        || text.contains("/tests/")
        || text.contains("_tests.")
        || text.ends_with("tests/mod.rs")
}

/// Weighted top-module edge counts found in one file's tokens.
fn scanfile(
    tokens: &[super::lex::Token],
    own: &str,
    alias: &str,
    libname: &str,
    rootname: &str,
    tops: &BTreeSet<String>,
    counts: &mut BTreeMap<String, usize>,
    depth: usize,
    globs: &mut usize,
) {
    let hit = |name: &str, counts: &mut BTreeMap<String, usize>| {
        if name != own && tops.contains(name) {
            *counts.entry(name.to_owned()).or_default() += 1;
        }
    };
    for i in 0..tokens.len() {
        if tokens.get(i + 2).is_some_and(|t| t.text == "*")
            && tokens
                .get(i + 1)
                .is_some_and(|t| t.kind == TokKind::Punct && t.text == "::")
            && (isident(&tokens[i], "super") || isident(&tokens[i], "crate"))
        {
            *globs += 1;
        }
        if isident(&tokens[i], "super") {
            // `super(::super)*::<name>` resolves to a top-level module
            // only when climbing `depth` levels lands on the crate root.
            let mut ups = 0usize;
            let mut j = i;
            while isident(&tokens[j], "super") {
                ups += 1;
                j += 2;
            }
            if ups == depth {
                if let Some(tok) = tokens.get(j) {
                    if tok.kind == TokKind::Ident {
                        hit(&tok.text.clone(), counts);
                    }
                }
            }
        }
        if isident(&tokens[i], libname) {
            if let Some(tok) = tokens.get(i + 2) {
                if tok.kind == TokKind::Ident {
                    hit(&tok.text.clone(), counts);
                }
            }
            if tokens.get(i + 2).is_some_and(|t| isident(t, rootname))
                && tokens
                    .get(i + 3)
                    .is_some_and(|t| t.kind == TokKind::Punct && t.text == "::")
            {
                if let Some(tok) = tokens.get(i + 4) {
                    if tok.kind == TokKind::Ident {
                        hit(&tok.text.clone(), counts);
                    }
                }
            }
        }
        if isident(&tokens[i], "crate") {
            if let Some(tok) = tokens.get(i + 2) {
                if tok.kind == TokKind::Ident {
                    hit(&tok.text.clone(), counts);
                }
            }
            if !alias.is_empty()
                && tokens.get(i + 2).is_some_and(|t| isident(t, alias))
                && tokens
                    .get(i + 3)
                    .is_some_and(|t| t.kind == TokKind::Punct && t.text == "::")
            {
                if let Some(tok) = tokens.get(i + 4) {
                    if tok.kind == TokKind::Ident {
                        hit(&tok.text.clone(), counts);
                    }
                }
            }
        }
    }
}

/// Tarjan SCC decomposition; result components of size > 1 are cycles.
fn components(modules: &[ModInfo]) -> Vec<Vec<String>> {
    let names: BTreeSet<String> = modules.iter().map(|m| m.name.clone()).collect();
    let mut index: BTreeMap<String, usize> = BTreeMap::new();
    let mut low: BTreeMap<String, usize> = BTreeMap::new();
    let mut counter = 0usize;
    let mut stack: Vec<String> = Vec::new();
    let mut onstack: BTreeSet<String> = BTreeSet::new();
    let mut out: Vec<Vec<String>> = Vec::new();
    fn visit(
        v: &str,
        modules: &[ModInfo],
        names: &BTreeSet<String>,
        index: &mut BTreeMap<String, usize>,
        low: &mut BTreeMap<String, usize>,
        counter: &mut usize,
        stack: &mut Vec<String>,
        onstack: &mut BTreeSet<String>,
        out: &mut Vec<Vec<String>>,
    ) {
        index.insert(v.to_owned(), *counter);
        low.insert(v.to_owned(), *counter);
        *counter += 1;
        stack.push(v.to_owned());
        onstack.insert(v.to_owned());
        if let Some(module) = modules.iter().find(|m| m.name == v) {
            for edge in &module.edges {
                let w = &edge.target;
                if !names.contains(w) {
                    continue;
                }
                if !index.contains_key(w) {
                    visit(w, modules, names, index, low, counter, stack, onstack, out);
                    let lw = low[w];
                    let lv = low[v];
                    low.insert(v.to_owned(), lv.min(lw));
                } else if onstack.contains(w) {
                    let iw = index[w];
                    let lv = low[v];
                    low.insert(v.to_owned(), lv.min(iw));
                }
            }
        }
        if low[v] == index[v] {
            let mut comp = Vec::new();
            loop {
                let w = stack.pop().expect("tarjan stack");
                onstack.remove(&w);
                let done = w == v;
                comp.push(w);
                if done {
                    break;
                }
            }
            out.push(comp);
        }
    }
    for module in modules {
        if !index.contains_key(&module.name) {
            visit(
                &module.name.clone(),
                modules,
                &names,
                &mut index,
                &mut low,
                &mut counter,
                &mut stack,
                &mut onstack,
                &mut out,
            );
        }
    }
    out
}

/// Dependency layers (`0` = foundation); cyclic components stay unlayered.
fn layers(modules: &[ModInfo]) -> (Vec<i32>, Vec<String>) {
    let comps = components(modules);
    let mut compof: BTreeMap<String, usize> = BTreeMap::new();
    for (idx, comp) in comps.iter().enumerate() {
        for name in comp {
            compof.insert(name.clone(), idx);
        }
    }
    let mut complayer: Vec<i32> = vec![-1; comps.len()];
    for (idx, comp) in comps.iter().enumerate() {
        if comp.len() > 1 {
            complayer[idx] = -1;
        }
    }
    let mut progress = true;
    while progress {
        progress = false;
        for (idx, comp) in comps.iter().enumerate() {
            if complayer[idx] >= 0 || comp.len() > 1 {
                continue;
            }
            let name = &comp[0];
            if let Some(module) = modules.iter().find(|m| &m.name == name) {
                let deps: Vec<usize> = module
                    .edges
                    .iter()
                    .filter_map(|e| compof.get(&e.target).copied())
                    .filter(|c| *c != idx)
                    .collect();
                let ready = deps
                    .iter()
                    .all(|c| complayer[*c] >= 0 || comps[*c].len() > 1);
                if ready {
                    complayer[idx] = deps
                        .iter()
                        .map(|c| {
                            if complayer[*c] < 0 {
                                0
                            } else {
                                complayer[*c] + 1
                            }
                        })
                        .max()
                        .unwrap_or(0);
                    progress = true;
                }
            }
        }
    }
    let result: Vec<i32> = modules.iter().map(|m| complayer[compof[&m.name]]).collect();
    let cycles: Vec<String> = comps
        .iter()
        .filter(|c| c.len() > 1)
        .flatten()
        .cloned()
        .collect();
    (result, cycles)
}

/// Cross-module `pub(crate)` uses from per-module identifier sets.
fn crossings(modules: &[ModInfo], idents: &BTreeMap<String, BTreeSet<String>>) -> Vec<CrossInfo> {
    // Only uniquely-defined crate items are attributable: a bare read of
    // `slot` cannot be charged to one of several defining modules.
    let mut definers: BTreeMap<&str, usize> = BTreeMap::new();
    for module in modules {
        for item in &module.crateitems {
            *definers.entry(item.as_str()).or_default() += 1;
        }
    }
    let mut out = Vec::new();
    for owner in modules {
        for item in &owner.crateitems {
            if definers.get(item.as_str()).copied().unwrap_or(0) != 1 {
                continue;
            }
            for user in modules {
                if user.name != owner.name
                    && idents.get(&user.name).is_some_and(|set| set.contains(item))
                {
                    out.push(CrossInfo {
                        owner: owner.name.clone(),
                        item: item.clone(),
                        usedby: user.name.clone(),
                    });
                }
            }
        }
    }
    out
}

/// Affinity grouping: bond strongest intra-layer edges first (union-find
/// under `MAXLOC`), so proposed crates are cohesive, not name-order packs.
/// Edges between groups only point at lower layers: the result stays a DAG.
fn partition(modules: &[ModInfo]) -> Vec<GroupInfo> {
    let mut parent: BTreeMap<String, String> = BTreeMap::new();
    let mut size: BTreeMap<String, usize> = BTreeMap::new();
    for module in modules {
        if module.layer >= 0 {
            parent.insert(module.name.clone(), module.name.clone());
            size.insert(module.name.clone(), module.loc + module.testloc);
        }
    }
    let own = size.clone();
    fn root(parent: &BTreeMap<String, String>, name: &str) -> String {
        let mut cur = name.to_owned();
        while parent[&cur] != cur {
            cur = parent[&cur].clone();
        }
        cur
    }
    let layermap: BTreeMap<&str, i32> =
        modules.iter().map(|m| (m.name.as_str(), m.layer)).collect();
    let mut edges: Vec<(usize, String, String)> = Vec::new();
    for module in modules {
        if module.layer < 0 {
            continue;
        }
        for edge in &module.edges {
            if layermap.get(edge.target.as_str()).copied() == Some(module.layer) {
                edges.push((edge.refs, module.name.clone(), edge.target.clone()));
            }
        }
    }
    edges.sort_by(|a, b| {
        b.0.cmp(&a.0)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.cmp(&b.2))
    });
    for (_, a, b) in edges {
        let (ra, rb) = (root(&parent, &a), root(&parent, &b));
        if ra != rb && size[&ra] + size[&rb] <= MAXLOC {
            let total = size[&ra] + size[&rb];
            parent.insert(rb.clone(), ra.clone());
            size.insert(ra, total);
        }
    }
    let mut grouped: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for module in modules {
        if module.layer >= 0 {
            grouped
                .entry(root(&parent, &module.name))
                .or_default()
                .push(module.name.clone());
        }
    }
    // Pack bonded components into layer-homogeneous bins (largest first);
    // mixing layers could reintroduce crate-level cycles.
    let mut comps: Vec<(i32, Vec<String>, usize)> = grouped
        .into_values()
        .map(|members| {
            let layer = layermap[members[0].as_str()];
            let loc: usize = members.iter().map(|n| own[n]).sum();
            (layer, members, loc)
        })
        .collect();
    comps.sort_by(|a, b| b.2.cmp(&a.2).then_with(|| a.1[0].cmp(&b.1[0])));
    let mut groups: Vec<(i32, GroupInfo)> = Vec::new();
    for (layer, members, loc) in comps {
        match groups
            .iter_mut()
            .find(|(l, g)| *l == layer && g.loc + loc <= MAXLOC)
        {
            Some((_, group)) => {
                group.loc += loc;
                group.modules.extend(members);
            }
            None => groups.push((
                layer,
                GroupInfo {
                    name: String::new(),
                    loc,
                    modules: members,
                },
            )),
        }
    }
    for (_, group) in &mut groups {
        group.modules.sort();
    }
    groups.sort_by(|a, b| (a.0, a.1.modules[0].as_str()).cmp(&(b.0, b.1.modules[0].as_str())));
    groups
        .into_iter()
        .enumerate()
        .map(|(idx, (layer, mut group))| {
            group.name = format!("g{layer}n{idx}");
            group
        })
        .collect()
}

/// Analyze one crate directory (`src/lib.rs` plus top-level modules).
pub fn analyze(root: &Path) -> Result<GraphReport, String> {
    let label = root
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    let libname = libnameof(root, &label);
    let src = root.join("src");
    let candidates = [
        src.join("lib.rs"),
        src.join("main.rs"),
        src.join("bin/baux/main.rs"),
    ];
    let lib = candidates
        .iter()
        .find(|p| p.is_file())
        .ok_or_else(|| format!("no lib.rs/main.rs in {}", root.display()))?
        .clone();
    analyzeat(&lib, &src, &label, &libname, 0)
}

/// `[lib] name` from Cargo.toml, falling back to the directory name.
fn libnameof(root: &Path, label: &str) -> String {
    if let Ok(text) = fs::read_to_string(root.join("Cargo.toml")) {
        let mut inlib = false;
        for line in text.lines() {
            let line = line.trim();
            if line.starts_with('[') {
                inlib = line == "[lib]";
            } else if inlib && line.starts_with("name") {
                if let Some(eq) = line.find('=') {
                    return line[eq + 1..].trim().trim_matches('"').replace('-', "_");
                }
            }
        }
    }
    label.replace('-', "_")
}

fn analyzeat(
    lib: &Path,
    src: &Path,
    label: &str,
    libname: &str,
    depth: i32,
) -> Result<GraphReport, String> {
    let libtext = fs::read_to_string(lib).map_err(|e| format!("read {}: {e}", lib.display()))?;
    analyzeinner(tokenize(&libtext), src.to_path_buf(), label, libname, depth)
}

/// Tokens inside an inline `mod <name> { … }` block at depth zero.
fn inlineblock(tokens: &[super::lex::Token], name: &str) -> Option<Vec<super::lex::Token>> {
    let mut depth: i32 = 0;
    let mut i = 0usize;
    while i < tokens.len() {
        let tok = &tokens[i];
        if tok.kind == TokKind::Punct && tok.text == "{" {
            depth += 1;
        } else if tok.kind == TokKind::Punct && tok.text == "}" {
            depth -= 1;
        } else if depth == 0
            && isident(tok, "mod")
            && tokens.get(i + 1).is_some_and(|t| t.text == name)
            && tokens.get(i + 2).is_some_and(|t| t.text == "{")
        {
            let mut inner = 1i32;
            let mut j = i + 3;
            let start = j;
            while j < tokens.len() && inner > 0 {
                if tokens[j].text == "{" {
                    inner += 1;
                } else if tokens[j].text == "}" {
                    inner -= 1;
                    if inner == 0 {
                        break;
                    }
                }
                j += 1;
            }
            return Some(tokens[start..j].to_vec());
        }
        i += 1;
    }
    None
}

fn analyzeinner(
    tokens: Vec<super::lex::Token>,
    src: PathBuf,
    label: &str,
    libname: &str,
    depth: i32,
) -> Result<GraphReport, String> {
    let src = &src;
    let alias = findalias(&tokens);
    let names: Vec<String> = topmods(&tokens);
    let tops: BTreeSet<String> = names.iter().cloned().collect();
    let mut idents: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut modules = Vec::new();
    let rootname = label.rsplit("::").next().unwrap_or(label);
    for name in &names {
        let mut files = modfiles(&src, name);
        if let Some(block) = inlineblock(&tokens, name) {
            for child in topmods(&block) {
                files.extend(modfiles(&src, &child));
            }
            files.sort();
            files.dedup();
        }
        let (mut loc, mut testloc) = (0usize, 0usize);
        let mut counts: BTreeMap<String, usize> = BTreeMap::new();
        let (mut statics, mut crateitems) = (Vec::new(), Vec::new());
        let mut globs = 0usize;
        for file in &files {
            if let Ok(text) = fs::read_to_string(file) {
                let lines = text.lines().count();
                if istestfile(file) {
                    testloc += lines;
                    continue;
                }
                let ftokens = tokenize(&text);
                let modpath = super::scan::file_modpath(src, file);
                let snap = parse_source(&text, &file.to_string_lossy(), libname, &modpath, file);
                let mut spans: Vec<(usize, usize)> = snap
                    .items
                    .iter()
                    .filter(|it| it.flags & (FLAG_TEST | FLAG_CFGTEST) != 0)
                    .map(|it| (it.start, it.end))
                    .collect();
                spans.sort();
                let mut testlines = 0usize;
                let mut merged: Option<(usize, usize)> = None;
                for (start, end) in spans {
                    match merged {
                        Some((ms, me)) if start <= me => {
                            merged = Some((ms, me.max(end)));
                        }
                        _ => {
                            if let Some((ms, me)) = merged.take()
                                && let Some(slice) = text.get(ms..me)
                            {
                                testlines += slice.lines().count();
                            }
                            merged = Some((start, end));
                        }
                    }
                }
                if let Some((ms, me)) = merged
                    && let Some(slice) = text.get(ms..me)
                {
                    testlines += slice.lines().count();
                }
                loc += lines.saturating_sub(testlines);
                testloc += testlines;
                for item in &snap.items {
                    if item.kind == ItemKind::Static && !statics.contains(&item.name) {
                        statics.push(item.name.clone());
                    }
                    if item.vis == ItemVis::Crate && !crateitems.contains(&item.name) {
                        crateitems.push(item.name.clone());
                    }
                }
                let seen = idents.entry(name.clone()).or_default();
                for item in &snap.items {
                    for read in &item.reads {
                        seen.insert(read.clone());
                    }
                }
                let modpath = super::scan::file_modpath(src, file);
                let depth = modpath.split("::").filter(|p| !p.is_empty()).count();
                scanfile(
                    &ftokens,
                    name,
                    &alias,
                    libname,
                    rootname,
                    &tops,
                    &mut counts,
                    depth,
                    &mut globs,
                );
            }
        }
        let edges: Vec<EdgeInfo> = counts
            .into_iter()
            .map(|(target, refs)| EdgeInfo { target, refs })
            .collect();
        modules.push(ModInfo {
            files: files.len(),
            name: name.clone(),
            loc,
            testloc,
            layer: 0,
            edges,
            statics,
            crateitems,
            globs,
        });
    }
    let (found, cycles) = layers(&modules);
    for (module, layer) in modules.iter_mut().zip(found) {
        module.layer = layer;
    }
    let crossings = crossings(&modules, &idents);
    let groups = partition(&modules);
    let mut subs = Vec::new();
    if depth < 2 {
        for module in &modules {
            if module.loc + module.testloc <= MAXLOC {
                continue;
            }
            let nested = src.join(&module.name).join("mod.rs");
            let flat = src.join(format!("{}.rs", module.name));
            let sublabel = format!("{label}::{}", module.name);
            let sub = if nested.is_file() {
                let dir = src.join(&module.name);
                analyzeat(&nested, &dir, &sublabel, libname, depth + 1)
            } else if flat.is_file() {
                let named = src.join(&module.name);
                let dir = if named.is_dir() { named } else { src.clone() };
                analyzeat(&flat, &dir, &sublabel, libname, depth + 1)
            } else if let Some(block) = inlineblock(&tokens, &module.name) {
                let named = src.join(&module.name);
                let dir = if named.is_dir() { named } else { src.clone() };
                analyzeinner(block, dir, &sublabel, libname, depth + 1)
            } else {
                continue;
            };
            if let Ok(sub) = sub
                && sub.modules.len() > 1
            {
                subs.push(sub);
            }
        }
    }
    Ok(GraphReport {
        crate_name: label.to_owned(),
        alias,
        modules,
        cycles,
        groups,
        crossings,
        subs,
    })
}
