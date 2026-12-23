//! Unit tests verifying Acar RSP early-cutoff, signature differentiation,
//! transitive reader closure `R_delta`, `impl` escalation, and `redb` memo
//! store.

use std::collections::BTreeMap;
use std::path::Path;

use super::lex::{TokKind, tokenize};
use super::memo::{CrateArt, MemoStore};
use super::overlay::rewrite_paths;
use super::parse::parse_source;
use super::rsp::plan_crates;
use super::scan::scan_crates;
use super::types::{CrateSpec, FileSnap, ItemVis, Regime};

const MOCK_CRATE: CrateSpec = CrateSpec {
    name: "mock-fbip",
    ident: "mock_fbip",
    src_dir: "src",
    lib_target: "//mock:lib",
    test_target: "//mock:unit",
    macos_only: false,
    deps: &[],
};

fn snap(path: &str, mod_prefix: &str, src: &str) -> FileSnap {
    parse_source(src, path, MOCK_CRATE.name, mod_prefix, Path::new(path))
}

#[test]
fn test_lex() {
    let src = r##"
// line comment with fn fake() {}
/* outer /* nested */ comment */
pub fn demo<'a>(s: &'a str) -> &'static str {
    let raw = r#"/* not a comment */"#;
    let ch = '\'';
    raw
}
"##;
    let toks = tokenize(src);
    assert!(toks.iter().all(|t| t.text != "fake"));
    assert!(
        toks.iter()
            .any(|t| t.kind == TokKind::Lifetime && t.text == "'a")
    );
    assert!(
        toks.iter()
            .any(|t| t.kind == TokKind::Literal && t.text.starts_with("r#\""))
    );
    assert!(
        toks.iter()
            .any(|t| t.kind == TokKind::Literal && t.text == "'\\''")
    );
}

#[test]
fn test_cutoff() {
    let v1 = "pub fn add(a: f64, b: f64) -> f64 { a + b }\n#[cfg(test)] mod tests { use super::*; #[test] fn test_add() { assert_eq!(add(1.0, 2.0), 3.0); } }";
    let v2 = "/// Added doc comment\n// plus line comment\npub fn add( a: f64,   b: f64 ) -> f64 {\n    /* block */\n    a + b\n}\n#[cfg(test)] mod tests { use super::*; #[test] fn test_add() { assert_eq!(add(1.0, 2.0), 3.0); } }";
    let mut prev = BTreeMap::new();
    prev.insert("src/math.rs".into(), snap("src/math.rs", "math", v1));
    let mut curr = BTreeMap::new();
    curr.insert("src/math.rs".into(), snap("src/math.rs", "math", v2));

    let steps = plan_crates(&[&MOCK_CRATE], &prev, &curr, true);
    assert_eq!(steps.len(), 1);
    assert_eq!(steps[0].regime, Regime::Cutoff);
    assert!(steps[0].tests.is_empty());
}

#[test]
fn test_sigdiff() {
    let base = "pub fn f(x: f64) -> f64 { x + 1.0 }\n#[cfg(test)] mod tests { use super::*; #[test] fn test_f() { assert_eq!(f(1.0), 2.0); } }";
    let body_edit = "pub fn f(x: f64) -> f64 { x + 2.0 }\n#[cfg(test)] mod tests { use super::*; #[test] fn test_f() { assert_eq!(f(1.0), 2.0); } }";
    let sig_edit = "pub fn f(x: f32) -> f32 { x + 1.0 }\n#[cfg(test)] mod tests { use super::*; #[test] fn test_f() { assert_eq!(f(1.0), 2.0); } }";

    let mut prev = BTreeMap::new();
    prev.insert("src/a.rs".into(), snap("src/a.rs", "a", base));

    let mut curr_body = BTreeMap::new();
    curr_body.insert("src/a.rs".into(), snap("src/a.rs", "a", body_edit));
    let s_body = plan_crates(&[&MOCK_CRATE], &prev, &curr_body, true);
    assert_eq!(s_body[0].regime, Regime::Patch);
    assert!(!s_body[0].pub_changed);
    assert_eq!(s_body[0].tests, vec!["a::tests::test_f".to_owned()]);

    let mut curr_sig = BTreeMap::new();
    curr_sig.insert("src/a.rs".into(), snap("src/a.rs", "a", sig_edit));
    let s_sig = plan_crates(&[&MOCK_CRATE], &prev, &curr_sig, true);
    assert_eq!(s_sig[0].regime, Regime::Select);
    assert!(s_sig[0].pub_changed);
}

#[test]
fn test_closure() {
    let v1 = r#"
pub fn leaf(x: f64) -> f64 { x * 2.0 }
pub fn mid(x: f64) -> f64 { leaf(x) + 1.0 }
pub fn other(x: f64) -> f64 { x - 1.0 }
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn test_mid() { assert_eq!(mid(3.0), 7.0); }
    #[test]
    fn test_other() { assert_eq!(other(3.0), 2.0); }
}
"#;
    let v2 = v1.replace("x * 2.0", "x * 3.0");
    let mut prev = BTreeMap::new();
    prev.insert("src/m.rs".into(), snap("src/m.rs", "m", v1));
    let mut curr = BTreeMap::new();
    curr.insert("src/m.rs".into(), snap("src/m.rs", "m", &v2));

    let steps = plan_crates(&[&MOCK_CRATE], &prev, &curr, true);
    assert_eq!(steps[0].regime, Regime::Patch);
    assert_eq!(steps[0].tests, vec!["m::tests::test_mid".to_owned()]);
    assert_eq!(steps[0].total_tests, 2);
}

#[test]
fn test_impl() {
    let v1 = r#"
pub struct Acc { pub x: f64 }
impl Acc {
    pub fn step(&self) -> f64 { self.x + 1.0 }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn test_acc() { let a = Acc { x: 1.0 }; assert_eq!(a.step(), 2.0); }
    #[test]
    fn test_unrelated() { assert_eq!(2 + 2, 4); }
}
"#;
    let v2 = v1.replace("self.x + 1.0", "self.x + 2.0");
    let mut prev = BTreeMap::new();
    prev.insert("src/acc.rs".into(), snap("src/acc.rs", "acc", v1));
    let mut curr = BTreeMap::new();
    curr.insert("src/acc.rs".into(), snap("src/acc.rs", "acc", &v2));

    let steps = plan_crates(&[&MOCK_CRATE], &prev, &curr, true);
    assert_eq!(steps[0].regime, Regime::Select);
    assert_eq!(steps[0].tests, vec!["acc::tests::test_acc".to_owned()]);
    assert_eq!(steps[0].total_tests, 2);
}

#[test]
fn test_memo() {
    let dir = std::env::temp_dir().join("baux_sac_memo_test");
    let _ = std::fs::remove_dir_all(&dir);
    let store = MemoStore::at(dir.join("sac.redb"));
    let s = snap("src/k.rs", "k", "pub fn k() -> u64 { 1 }");
    let mut map = BTreeMap::new();
    map.insert(s.rel_path.clone(), s.clone());
    store.save_snaps(&[MOCK_CRATE.name], &map).unwrap();
    let loaded = store.load_snaps().unwrap();
    assert_eq!(loaded.get("src/k.rs"), Some(&s));

    let art = CrateArt {
        rustc: "/bin/rustc".into(),
        sysroot: "/sys".into(),
        rlib: "/a.rlib".into(),
        deps_dir: "/deps".into(),
    };
    store.save_art(MOCK_CRATE.name, &art).unwrap();
    assert_eq!(store.load_art(MOCK_CRATE.name).unwrap(), Some(art));
    store.clear().unwrap();
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn test_attrs() {
    let src = "#[inline]\npub(crate) const unsafe fn f(x: u32) -> u32 { x }\n";
    let base = snap("src/a.rs", "a", src);
    let item = &base.items[0];
    assert_eq!(item.name, "f");
    assert_eq!(item.vis, ItemVis::Crate);
    assert!(item.is_unsafe());
    assert!(item.is_constfn());
    for changed in [
        src.replace("#[inline]", "#[cold]"),
        src.replace("pub(crate)", "pub(super)"),
        src.replace("const unsafe", "unsafe const"),
    ] {
        let next = snap("src/a.rs", "a", &changed);
        assert_ne!(next.items[0].sig_hash, item.sig_hash, "{changed}");
    }
}

#[test]
fn test_rewrite() {
    let src = "use crate::foo::bar;\npub(crate) fn f() { let s = \"crate::foo\"; /* super::x */ super::x(); super::super::y(); self::z(); }\n";
    let out = rewrite_paths(src, "baux_crate", "m::sub");
    assert!(out.contains("use baux_crate::foo::bar;"), "{out}");
    assert!(out.contains("\"crate::foo\""), "{out}");
    assert!(out.contains("/* super::x */"), "{out}");
    assert!(out.contains("baux_crate::m::x();"), "{out}");
    assert!(out.contains("baux_crate::y();"), "{out}");
    assert!(out.contains("pub(crate) fn f()"), "{out}");
    assert!(out.contains("self::z()"), "{out}");
}

#[test]
fn test_scan() {
    let root = std::env::temp_dir().join("baux_sac_scan_test");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(root.join("src")).unwrap();
    let path = root.join("src/a.rs");
    std::fs::write(&path, "pub fn f() -> u32 { 1 }\n").unwrap();
    let spec = CrateSpec {
        src_dir: "src",
        ..MOCK_CRATE
    };
    let before = scan_crates(&root, &[&spec], &BTreeMap::new());
    let mtime = std::fs::metadata(&path).unwrap().modified().unwrap();
    std::fs::write(&path, "pub fn f() -> u32 { 2 }\n").unwrap();
    std::fs::File::options()
        .write(true)
        .open(&path)
        .unwrap()
        .set_times(std::fs::FileTimes::new().set_modified(mtime))
        .unwrap();
    let after = scan_crates(&root, &[&spec], &before);
    assert_ne!(before["src/a.rs"], after["src/a.rs"]);
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn test_graph() {
    let root = std::env::temp_dir().join(format!("modgraph{}", std::process::id()));
    let src = root.join("src");
    std::fs::create_dir_all(&src).unwrap();
    std::fs::write(
        src.join("lib.rs"),
        "pub use crate as demo;\npub mod alpha;\npub mod beta;\n",
    )
    .unwrap();
    std::fs::write(
        src.join("alpha.rs"),
        "pub fn f() { let _ = super::beta::g(); let _ = crate::demo::beta::g(); }\n",
    )
    .unwrap();
    std::fs::write(
        src.join("beta.rs"),
        "pub static TABLE: u32 = 1;\npub fn g() {}\n",
    )
    .unwrap();
    let report = super::graph::analyze(&root).unwrap();
    assert_eq!(report.alias, "demo");
    assert!(report.cycles.is_empty());
    let alpha = report.modules.iter().find(|m| m.name == "alpha").unwrap();
    let beta = report.modules.iter().find(|m| m.name == "beta").unwrap();
    assert_eq!(beta.layer, 0);
    assert_eq!(alpha.layer, 1);
    assert_eq!(alpha.edges.len(), 1);
    assert_eq!(alpha.edges[0].target, "beta");
    assert_eq!(alpha.edges[0].refs, 2);
    assert_eq!(beta.statics, vec!["TABLE".to_owned()]);
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn test_partition() {
    let root = std::env::temp_dir().join(format!("modpart{}", std::process::id()));
    let src = root.join("src");
    std::fs::create_dir_all(&src).unwrap();
    std::fs::write(
        src.join("lib.rs"),
        "pub mod alpha;\npub mod beta;\npub mod gamma;\n",
    )
    .unwrap();
    std::fs::write(
        src.join("alpha.rs"),
        "pub fn f() { let _ = super::beta::h(); }\n",
    )
    .unwrap();
    std::fs::write(src.join("beta.rs"), "pub(crate) fn h() {}\npub fn g() {}\n").unwrap();
    std::fs::write(src.join("gamma.rs"), "pub fn k() {}\n").unwrap();
    let report = super::graph::analyze(&root).unwrap();
    assert_eq!(report.groups.len(), 2);
    assert!(report.groups.iter().all(|g| g.loc <= super::graph::MAXLOC));
    assert_eq!(report.crossings.len(), 1);
    assert_eq!(report.crossings[0].owner, "beta");
    assert_eq!(report.crossings[0].item, "h");
    assert_eq!(report.crossings[0].usedby, "alpha");
    let _ = std::fs::remove_dir_all(&root);
}
