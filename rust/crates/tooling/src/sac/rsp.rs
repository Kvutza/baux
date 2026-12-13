//! Acar RSP-tree Dynamic Dependence Graph and four-regime change propagation
//! (`[ABBA21]` Algorithm 1, `[ABH02]`, `[MMP18]`).

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use super::types::{CrateSpec, FileSnap, ItemKind, ItemNode, ItemVis, PlanStep, Regime};

struct CrateGraph<'a> {
    nodes: Vec<(&'a str, &'a ItemNode)>,
    readers: BTreeMap<&'a str, Vec<usize>>,
    by_id: BTreeMap<&'a str, usize>,
    total_tests: usize,
}

impl<'a> CrateGraph<'a> {
    fn build(files: &[&'a FileSnap]) -> Self {
        let mut nodes = Vec::new();
        let mut readers: BTreeMap<&'a str, Vec<usize>> = BTreeMap::new();
        let mut by_id = BTreeMap::new();
        let mut total_tests = 0usize;
        for snap in files {
            for item in &snap.items {
                let idx = nodes.len();
                if item.is_test() && !item.is_ignored() {
                    total_tests += 1;
                }
                by_id.insert(item.id.as_str(), idx);
                for sym in &item.reads {
                    readers.entry(sym.as_str()).or_default().push(idx);
                }
                if !item.owner.is_empty() {
                    readers.entry(item.owner.as_str()).or_default().push(idx);
                }
                nodes.push((snap.rel_path.as_str(), item));
            }
        }
        Self {
            nodes,
            readers,
            by_id,
            total_tests,
        }
    }

    fn propagate(&self, seeds: &[usize]) -> BTreeSet<usize> {
        let mut visited = BTreeSet::new();
        let mut queue = VecDeque::new();
        for &idx in seeds {
            if visited.insert(idx) {
                queue.push_back(idx);
            }
        }
        while let Some(idx) = queue.pop_front() {
            let (_, item) = self.nodes[idx];
            let scope = (item.vis == ItemVis::Private).then_some(item.mod_path.as_str());
            self.enqueue_sym(item.name.as_str(), scope, &mut visited, &mut queue);
            if !item.owner.is_empty() && implicit_method(item.name.as_str()) {
                self.enqueue_sym(item.owner.as_str(), None, &mut visited, &mut queue);
            }
        }
        visited
    }

    fn enqueue_sym(
        &self,
        sym: &str,
        scope: Option<&str>,
        visited: &mut BTreeSet<usize>,
        queue: &mut VecDeque<usize>,
    ) {
        let Some(list) = self.readers.get(sym) else {
            return;
        };
        for &next in list {
            if let Some(mod_path) = scope
                && !in_modscope(mod_path, self.nodes[next].1.mod_path.as_str())
            {
                continue;
            }
            if visited.insert(next) {
                queue.push_back(next);
            }
        }
    }
}

fn in_modscope(def_mod: &str, user_mod: &str) -> bool {
    def_mod.is_empty()
        || user_mod == def_mod
        || user_mod
            .strip_prefix(def_mod)
            .is_some_and(|rest| rest.starts_with("::"))
}

fn implicit_method(name: &str) -> bool {
    matches!(
        name,
        "drop"
            | "deref"
            | "deref_mut"
            | "index"
            | "index_mut"
            | "clone"
            | "default"
            | "from"
            | "into"
            | "try_from"
            | "try_into"
            | "fmt"
            | "eq"
            | "ne"
            | "cmp"
            | "partial_cmp"
            | "hash"
            | "add"
            | "sub"
            | "mul"
            | "div"
            | "neg"
            | "next"
    )
}

struct CrateDiff {
    dirty_files: Vec<String>,
    sig_dirty: Vec<usize>,
    body_dirty: Vec<usize>,
    env_dirty: bool,
    asset_dirty: bool,
    macro_dirty: bool,
    pub_changed: bool,
    removed_any: bool,
}

fn diff_crate<'a>(
    prev_map: &BTreeMap<String, FileSnap>,
    curr_files: &[&'a FileSnap],
    graph: &CrateGraph<'a>,
    crate_name: &str,
) -> CrateDiff {
    let mut diff = CrateDiff {
        dirty_files: Vec::new(),
        sig_dirty: Vec::new(),
        body_dirty: Vec::new(),
        env_dirty: false,
        asset_dirty: false,
        macro_dirty: false,
        pub_changed: false,
        removed_any: false,
    };
    let curr_paths: BTreeSet<&str> = curr_files.iter().map(|f| f.rel_path.as_str()).collect();
    for old in prev_map.values() {
        if old.crate_name == crate_name && !curr_paths.contains(old.rel_path.as_str()) {
            diff.removed_any = true;
            diff.pub_changed = true;
        }
    }
    for snap in curr_files {
        diff_file(prev_map.get(&snap.rel_path), snap, graph, &mut diff);
    }
    diff
}

fn diff_file(
    old_opt: Option<&FileSnap>,
    curr: &FileSnap,
    graph: &CrateGraph<'_>,
    diff: &mut CrateDiff,
) {
    let Some(old) = old_opt else {
        mark_new(curr, graph, diff);
        return;
    };
    if old == curr {
        return;
    }
    let mut touched = false;
    if old.env_hash != curr.env_hash {
        diff.env_dirty = true;
        touched = true;
        if old.has_macros() || curr.has_macros() {
            diff.macro_dirty = true;
        }
    }
    if old.assets != curr.assets {
        diff.asset_dirty = true;
        touched = true;
    }
    if curr.has_linemacro() && (old.byte_len != curr.byte_len || old.mtime_ns != curr.mtime_ns) {
        diff.env_dirty = true;
        touched = true;
    }
    let old_items: BTreeMap<&str, &ItemNode> =
        old.items.iter().map(|it| (it.id.as_str(), it)).collect();
    let curr_ids: BTreeSet<&str> = curr.items.iter().map(|it| it.id.as_str()).collect();
    for oit in &old.items {
        if !curr_ids.contains(oit.id.as_str()) {
            diff.env_dirty = true;
            touched = true;
            if oit.vis == ItemVis::Public {
                diff.pub_changed = true;
            }
        }
    }
    for cit in &curr.items {
        if compare_item(old_items.get(cit.id.as_str()).copied(), cit, graph, diff) {
            touched = true;
        }
    }
    if touched {
        diff.dirty_files.push(curr.rel_path.clone());
    }
}

fn mark_new(curr: &FileSnap, graph: &CrateGraph<'_>, diff: &mut CrateDiff) {
    diff.dirty_files.push(curr.rel_path.clone());
    diff.env_dirty = true;
    diff.pub_changed = true;
    for cit in &curr.items {
        if let Some(&idx) = graph.by_id.get(cit.id.as_str()) {
            diff.sig_dirty.push(idx);
        }
    }
}

fn compare_item(
    old_opt: Option<&ItemNode>,
    curr: &ItemNode,
    graph: &CrateGraph<'_>,
    diff: &mut CrateDiff,
) -> bool {
    let Some(&idx) = graph.by_id.get(curr.id.as_str()) else {
        return false;
    };
    let Some(old) = old_opt else {
        diff.sig_dirty.push(idx);
        if curr.vis == ItemVis::Public {
            diff.pub_changed = true;
        }
        return true;
    };
    if old.sig_hash != curr.sig_hash || old.vis != curr.vis || old.flags != curr.flags {
        diff.sig_dirty.push(idx);
        if curr.vis == ItemVis::Public || old.vis == ItemVis::Public {
            diff.pub_changed = true;
        }
        return true;
    }
    if old.body_hash != curr.body_hash {
        diff.body_dirty.push(idx);
        return true;
    }
    false
}

fn pure_free(item: &ItemNode) -> bool {
    item.kind == ItemKind::Fn
        && !item.in_impl()
        && !item.in_cfgtest()
        && !item.is_test()
        && !item.is_unsafe()
}

fn patch_node(item: &ItemNode) -> bool {
    item.is_test() || pure_free(item) || (item.in_cfgtest() && !item.in_impl())
}

fn can_patch(
    diff: &CrateDiff,
    curr_map: &BTreeMap<String, FileSnap>,
    graph: &CrateGraph<'_>,
    closure: &BTreeSet<usize>,
    tests: &[String],
) -> bool {
    if diff.dirty_files.len() != 1
        || diff.env_dirty
        || diff.asset_dirty
        || diff.macro_dirty
        || diff.removed_any
        || !diff.sig_dirty.is_empty()
        || diff.body_dirty.is_empty()
        || tests.is_empty()
    {
        return false;
    }
    let only_file = diff.dirty_files[0].as_str();
    let Some(snap) = curr_map.get(only_file) else {
        return false;
    };
    if snap.has_macros() || snap.has_linemacro() || !snap.assets.is_empty() {
        return false;
    }
    if !diff
        .body_dirty
        .iter()
        .all(|&i| patch_node(graph.nodes[i].1))
    {
        return false;
    }
    for &idx in closure {
        let (path, item) = graph.nodes[idx];
        if path != only_file || !patch_node(item) {
            return false;
        }
    }
    true
}

/// Plan self-adjusting change propagation across `specs` given `prev` and
/// `curr` snapshots.
pub fn plan_crates(
    specs: &[&CrateSpec],
    prev: &BTreeMap<String, FileSnap>,
    curr: &BTreeMap<String, FileSnap>,
    allow_patch: bool,
) -> Vec<PlanStep> {
    let mut pub_sig: BTreeSet<&str> = BTreeSet::new();
    let mut pub_syms: BTreeMap<&str, BTreeSet<String>> = BTreeMap::new();
    let mut steps = Vec::with_capacity(specs.len());
    for spec in specs {
        let files: Vec<&FileSnap> = curr
            .values()
            .filter(|f| f.crate_name == spec.name)
            .collect();
        let dep_sig = spec.deps.iter().any(|d| pub_sig.contains(d));
        let dep_syms = collect_depsyms(spec, &pub_syms);
        let (step, out_syms) = plan_one(
            spec,
            specs,
            &files,
            prev,
            curr,
            dep_sig,
            &dep_syms,
            allow_patch,
        );
        if step.pub_changed {
            pub_sig.insert(spec.name);
        }
        if !out_syms.is_empty() {
            pub_syms.insert(spec.name, out_syms);
        }
        steps.push(step);
    }
    steps
}

fn collect_depsyms(
    spec: &CrateSpec,
    pub_syms: &BTreeMap<&str, BTreeSet<String>>,
) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    for dep in spec.deps {
        if let Some(syms) = pub_syms.get(dep) {
            out.extend(syms.iter().cloned());
        }
    }
    out
}

fn down_reads(
    specs: &[&CrateSpec],
    crate_name: &str,
    syms: &BTreeSet<String>,
    curr: &BTreeMap<String, FileSnap>,
) -> bool {
    if syms.is_empty() {
        return false;
    }
    let down: BTreeSet<&str> = specs
        .iter()
        .filter(|s| s.deps.contains(&crate_name))
        .map(|s| s.name)
        .collect();
    if down.is_empty() {
        return false;
    }
    curr.values()
        .filter(|f| down.contains(f.crate_name.as_str()))
        .flat_map(|f| &f.items)
        .any(|it| it.reads.iter().any(|r| syms.contains(r)))
}

fn crate_clean(crate_name: &str, files: &[&FileSnap], prev: &BTreeMap<String, FileSnap>) -> bool {
    let prev_count = prev.values().filter(|f| f.crate_name == crate_name).count();
    if prev_count != files.len() {
        return false;
    }
    files.iter().all(|f| prev.get(&f.rel_path) == Some(*f))
}

fn count_tests(files: &[&FileSnap]) -> usize {
    files
        .iter()
        .flat_map(|f| &f.items)
        .filter(|it| it.is_test() && !it.is_ignored())
        .count()
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum DepKind {
    None,
    Sig,
    Body,
}

#[allow(clippy::too_many_arguments)]
fn plan_one(
    spec: &CrateSpec,
    specs: &[&CrateSpec],
    files: &[&FileSnap],
    prev: &BTreeMap<String, FileSnap>,
    curr: &BTreeMap<String, FileSnap>,
    dep_sig: bool,
    dep_syms: &BTreeSet<String>,
    allow_patch: bool,
) -> (PlanStep, BTreeSet<String>) {
    if !dep_sig && dep_syms.is_empty() && crate_clean(spec.name, files, prev) {
        let step = PlanStep {
            crate_name: spec.name.to_owned(),
            lib_target: spec.lib_target.to_owned(),
            test_target: spec.test_target.to_owned(),
            regime: Regime::Cutoff,
            reason: "span-free AST and assets unchanged".into(),
            dirty_files: Vec::new(),
            dirty_items: Vec::new(),
            closure_fns: Vec::new(),
            tests: Vec::new(),
            total_tests: count_tests(files),
            pub_changed: false,
        };
        return (step, BTreeSet::new());
    }
    let graph = CrateGraph::build(files);
    let diff = diff_crate(prev, files, &graph, spec.name);
    let mut seeds = diff.sig_dirty.clone();
    seeds.extend_from_slice(&diff.body_dirty);
    for sym in dep_syms {
        if let Some(list) = graph.readers.get(sym.as_str()) {
            seeds.extend_from_slice(list);
        }
    }
    let has_local = !diff.dirty_files.is_empty() || diff.removed_any;
    if !has_local && !dep_sig && seeds.is_empty() {
        let step = PlanStep {
            crate_name: spec.name.to_owned(),
            lib_target: spec.lib_target.to_owned(),
            test_target: spec.test_target.to_owned(),
            regime: Regime::Cutoff,
            reason: "span-free AST and assets unchanged".into(),
            dirty_files: Vec::new(),
            dirty_items: Vec::new(),
            closure_fns: Vec::new(),
            tests: Vec::new(),
            total_tests: graph.total_tests,
            pub_changed: false,
        };
        return (step, BTreeSet::new());
    }
    let closure = graph.propagate(&seeds);
    let mut dirty_items: Vec<String> = seeds.iter().map(|&i| graph.nodes[i].1.id.clone()).collect();
    dirty_items.sort();
    dirty_items.dedup();
    let mut closure_fns = Vec::new();
    let mut tests = Vec::new();
    let mut out_syms = BTreeSet::new();
    for &idx in &closure {
        let (_, item) = graph.nodes[idx];
        if item.vis == ItemVis::Public && !item.in_cfgtest() {
            out_syms.insert(item.name.clone());
        }
        if item.is_test() && !item.is_ignored() {
            tests.push(item.test_filter());
        } else if item.kind == ItemKind::Fn {
            closure_fns.push(item.id.clone());
        }
    }
    tests.sort();
    tests.dedup();
    closure_fns.sort();
    closure_fns.dedup();
    let patch_ok = allow_patch && !dep_sig && !down_reads(specs, spec.name, &out_syms, curr);
    let dep_kind = if dep_sig {
        DepKind::Sig
    } else if !has_local && !seeds.is_empty() {
        DepKind::Body
    } else {
        DepKind::None
    };
    let (regime, reason) = choose_regime(
        spec, &diff, curr, &graph, &closure, &tests, dep_kind, patch_ok,
    );
    let step = PlanStep {
        crate_name: spec.name.to_owned(),
        lib_target: spec.lib_target.to_owned(),
        test_target: spec.test_target.to_owned(),
        regime,
        reason,
        dirty_files: diff.dirty_files,
        dirty_items,
        closure_fns,
        tests,
        total_tests: graph.total_tests,
        pub_changed: diff.pub_changed || dep_sig,
    };
    (step, out_syms)
}

#[allow(clippy::too_many_arguments)]
fn choose_regime(
    spec: &CrateSpec,
    diff: &CrateDiff,
    curr: &BTreeMap<String, FileSnap>,
    graph: &CrateGraph<'_>,
    closure: &BTreeSet<usize>,
    tests: &[String],
    dep_kind: DepKind,
    allow_patch: bool,
) -> (Regime, String) {
    let no_local = diff.dirty_files.is_empty() && !diff.removed_any;
    if dep_kind == DepKind::Sig && no_local {
        return (
            Regime::Select,
            format!("upstream public signature changed for {}", spec.name),
        );
    }
    if dep_kind == DepKind::Body && no_local {
        return (
            Regime::Select,
            format!(
                "upstream public body changed ({} affected tests)",
                tests.len()
            ),
        );
    }
    if allow_patch && dep_kind == DepKind::None && can_patch(diff, curr, graph, closure, tests) {
        return (
            Regime::Patch,
            format!("closed pure free-fn body edit ({} tests)", tests.len()),
        );
    }
    if diff.macro_dirty || diff.removed_any || tests.len() > 48 {
        return (
            Regime::Full,
            format!("broad/macro edit ({} affected tests)", tests.len()),
        );
    }
    (
        Regime::Select,
        format!("shallow rebuild + {} exact tests", tests.len()),
    )
}
