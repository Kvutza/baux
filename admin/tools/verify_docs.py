#!/usr/bin/env python3
"""Static AST/PyO3 documentation, anchor, and snippet contract verifier.

Verifies `forest/trees/*.tree` without requiring the native `baux.baux_rust`
shared library or building the HTML bundle.
"""

from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

_ADMIN = str(Path(__file__).resolve().parents[1])
if _ADMIN not in sys.path:
    sys.path.insert(0, _ADMIN)

from tools.docs_scan import (
    PYO3_DIR,
    PYTHON_PKG,
    ROOT,
    CallableSig,
    dataclass_sig,
    func_sig,
    is_dataclass,
    module_name,
    parse_pre,
    pre_blocks,
    pyo3_tokens,
    root_exports,
    scan_pyo3,
    scan_python,
)

__all__ = [
    "PYO3_DIR",
    "PYTHON_PKG",
    "ROOT",
    "CallableSig",
    "check_docs",
    "dataclass_sig",
    "func_sig",
    "is_dataclass",
    "main",
    "module_name",
    "parse_pre",
    "pre_blocks",
    "pyo3_tokens",
    "scan_pyo3",
    "scan_python",
]

TREES_DIR = ROOT / "forest" / "trees"

ANCHOR_RE = re.compile(
    r"github\.com/Kvutza/baux/blob/main/"
    r"([a-zA-Z0-9_./-]+\.[a-zA-Z0-9]+)#L(\d+)(?:-L(\d+))?"
)
ENTRY_RE = re.compile(
    r"\[data-symbol\]\{(baux\.[^}]+)\}\[data-kind\]\{([^}]+)\}"
    r"(?:\[data-module\]\{([^}]+)\})?.*?\\pre\{(.*?)\n\s*\}",
    flags=re.DOTALL,
)
DECL_LINE_RE = re.compile(
    r"^(?:async\s+def\s+|def\s+|class\s+|pub(?:\([^)]*\))?\s+|fn\s+|struct\s+|"
    r"enum\s+|type\s+|const\s+|static\s+|trait\s+|impl\b|@|"
    r"[A-Za-z_][A-Za-z0-9_]*\s*(?::[^=]+)?=\s*)"
)
_EXTRA_BAUX = frozenset(
    {
        "enn",
        "benchmarks",
        "config",
        "experiment",
        "optuna",
        "region",
        "surrogate",
        "experimental",
    }
)


def _checksymbols(ref_content: str, errors: list[str]) -> int:
    symbols = re.findall(r"\[data-symbol\]\{(baux\.[^}]+)\}", ref_content)
    if not symbols or len(symbols) != len(set(symbols)):
        errors.append(
            "expected non-empty unique [data-symbol] entries across API trees, "
            f"found {len(symbols)} ({len(set(symbols))} unique)"
        )
    for symbol in symbols:
        if f"[id]{{{symbol}}}" not in ref_content:
            errors.append(f"missing [id]{{{symbol}}} target for API entry")
        if f".html#{symbol})" not in ref_content:
            errors.append(f"missing .html#{symbol}) self/cross link for API entry")
    return len(symbols)


def _checkentry(
    page: Path,
    match: re.Match[str],
    maps: tuple[
        dict[str, list[CallableSig]],
        dict[tuple[str, str], list[CallableSig]],
        dict[str, list[CallableSig]],
    ],
    errors: list[str],
) -> int:
    py_sigs, mod_sigs, pyo3_sigs = maps
    sym, kind, mod_name, pre = (
        match.group(1),
        match.group(2),
        match.group(3),
        match.group(4).strip(),
    )
    short = sym.split(".", 1)[1]
    if pre.startswith("class ") or f"baux.{short}(" not in pre:
        return 0
    try:
        doc_params, doc_kwonly, doc_defaults = parse_pre(sym, pre)
    except SyntaxError as err:
        errors.append(f"{page.name} {sym}: unparseable \\pre signature ({err})")
        return 0
    mod_cands = mod_sigs.get((mod_name, short), []) if mod_name else []
    candidates = mod_cands or (py_sigs.get(short, []) + pyo3_sigs.get(short, []))
    if not candidates:
        return 0
    matched = any(
        cand.params == doc_params
        and cand.kwonly == doc_kwonly
        and (cand.has_default is None or cand.has_default == doc_defaults)
        for cand in candidates
    )
    if not matched and kind in ("function", "class"):
        rendered = [f"{c.source}:{c.lineno}({', '.join(c.params)})" for c in candidates]
        errors.append(
            f"{page.name} {sym}: documented params {doc_params} "
            f"(kw={doc_kwonly}) do not match code {', '.join(rendered)}"
        )
    return 1


def _checksigs(
    pages: list[Path],
    maps: tuple[
        dict[str, list[CallableSig]],
        dict[tuple[str, str], list[CallableSig]],
        dict[str, list[CallableSig]],
    ],
    errors: list[str],
) -> int:
    total = 0
    for page in pages:
        content = page.read_text(encoding="utf-8")
        for match in ENTRY_RE.finditer(content):
            total += _checkentry(page, match, maps, errors)
    return total


def _checkanchor(tree: Path, idx: int, match: re.Match[str], errors: list[str]) -> None:
    rel, l1_str, l2_str = match.group(1), match.group(2), match.group(3)
    l1 = int(l1_str)
    l2 = int(l2_str) if l2_str else l1
    target = ROOT / rel
    if not target.is_file():
        errors.append(f"{tree.name}:{idx}: missing anchor file {rel}")
        return
    src_lines = target.read_text(encoding="utf-8").splitlines()
    if l1 < 1 or l2 < l1 or l2 > len(src_lines):
        errors.append(
            f"{tree.name}:{idx}: anchor {rel}#L{l1_str} out of bounds "
            f"(len={len(src_lines)})"
        )
        return
    if not DECL_LINE_RE.match(src_lines[l1 - 1].strip()):
        errors.append(
            f"{tree.name}:{idx}: anchor {rel}#L{l1} points to "
            f"non-declaration line {src_lines[l1 - 1].strip()!r}"
        )


def _checkanchors(all_trees: list[Path], errors: list[str]) -> int:
    checked = 0
    for tree in all_trees:
        for idx, line in enumerate(tree.read_text(encoding="utf-8").splitlines(), 1):
            for match in ANCHOR_RE.finditer(line):
                checked += 1
                _checkanchor(tree, idx, match, errors)
    return checked


def _pagehtml(tree: Path, text: str) -> str:
    slug_m = re.search(r"\\meta\{slug\}\{([^}]+)\}", text)
    if slug_m:
        return slug_m.group(1) + ".html"
    if tree.stem == "baux-0007":
        return "docs.html"
    if tree.stem == "baux-0001":
        return "index.html"
    return tree.stem + ".html"


def _checklinelinks(
    tree: Path,
    idx: int,
    line: str,
    ids_by_page: dict[str, set[str]],
    errors: list[str],
) -> None:
    for match in re.finditer(r"\(([a-z0-9_-]+\.html)#([^)]+)\)", line):
        page, anchor = match.group(1), match.group(2)
        if page in ids_by_page and anchor not in ids_by_page[page]:
            errors.append(f"{tree.name}:{idx}: dead internal anchor {page}#{anchor}")


def _checkinternal(all_trees: list[Path], errors: list[str]) -> None:
    ids_by_page: dict[str, set[str]] = {}
    texts = [(tree, tree.read_text(encoding="utf-8")) for tree in all_trees]
    for tree, text in texts:
        ids_by_page.setdefault(_pagehtml(tree, text), set()).update(
            re.findall(r"\[id\]\{([^}]+)\}", text)
        )
    for tree, text in texts:
        for idx, line in enumerate(text.splitlines(), 1):
            _checklinelinks(tree, idx, line, ids_by_page, errors)


def _checksnippet(
    tree: Path,
    lineno: int,
    snippet: str,
    py_sigs: dict[str, list[CallableSig]],
    valid_baux: set[str],
    errors: list[str],
) -> None:
    try:
        mod = ast.parse(snippet, filename=f"{tree.name}:{lineno}")
    except SyntaxError as err:
        errors.append(f"{tree.name}:{lineno}: Python snippet syntax error: {err}")
        return
    for node in ast.walk(mod):
        if (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id == "baux"
            and node.attr not in valid_baux
        ):
            errors.append(f"{tree.name}:{lineno}: unknown baux.{node.attr} in snippet")
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "baux"
        ):
            cands = [c for c in py_sigs.get(node.func.attr, []) if c.kind == "py_def"]
            if cands:
                errors.extend(
                    f"{tree.name}:{lineno}: unknown keyword {kw.arg!r} "
                    f"in baux.{node.func.attr}()"
                    for kw in node.keywords
                    if kw.arg is not None and not any(kw.arg in c.params for c in cands)
                )


def _checksnippets(
    all_trees: list[Path],
    py_sigs: dict[str, list[CallableSig]],
    valid_baux: set[str],
    errors: list[str],
) -> int:
    checked = 0
    for tree in all_trees:
        text = tree.read_text(encoding="utf-8")
        for lineno, body in pre_blocks(text):
            snippet = body.strip()
            if "import baux" not in snippet:
                continue
            checked += 1
            _checksnippet(tree, lineno, snippet, py_sigs, valid_baux, errors)
    return checked


def _checkversions(errors: list[str]) -> None:
    import tomllib

    cargo = tomllib.loads((ROOT / "Cargo.toml").read_text(encoding="utf-8"))
    ver = cargo["workspace"]["package"]["version"]
    checks: list[tuple[str, str]] = [
        ("pyproject.toml", f'version = "{ver}"'),
        ("python/baux/__init__.py", f'return "{ver}"'),
        (".buckconfig", f"release_version = {ver}"),
        ("BUCK", f'read_config("baux", "release_version", "{ver}")'),
        ("admin/targets.bzl", f'"version": "{ver}",'),
        (
            "admin/buck2/cuda/defs.bzl",
            f'read_config("baux", "release_version", "{ver}")',
        ),
        ("rust/crates/cuda/Cargo.toml", f'version = "{ver}"'),
        ("rust/crates/cuda/device/Cargo.toml", f'version = "{ver}"'),
        ("rust/crates/cuda/BUCK", f'"CARGO_PKG_VERSION", "{ver}"'),
    ]
    for rel, needle in checks:
        if needle not in (ROOT / rel).read_text(encoding="utf-8"):
            errors.append(f"{rel}: version mismatch (expected `{needle}`)")


def check_docs() -> tuple[int, int, int, int]:
    """Run symbol, signature, anchor, and snippet checks over `forest/trees`."""
    py_sigs, mod_sigs = scan_python()
    pyo3_sigs = scan_pyo3()
    pages = [TREES_DIR / "baux-0007.tree", *sorted(TREES_DIR.glob("api-*.tree"))]
    all_trees = sorted(TREES_DIR.glob("*.tree"))
    ref_content = "\n".join(p.read_text(encoding="utf-8") for p in pages)
    errors: list[str] = []

    _checkversions(errors)
    sym_count = _checksymbols(ref_content, errors)
    sigs_checked = _checksigs(pages, (py_sigs, mod_sigs, pyo3_sigs), errors)
    anchors_checked = _checkanchors(all_trees, errors)
    _checkinternal(all_trees, errors)
    valid_baux = root_exports() | set(_EXTRA_BAUX)
    snippets_checked = _checksnippets(all_trees, py_sigs, valid_baux, errors)

    if errors:
        raise ValueError(
            "Documentation / API contract violation(s):\n  " + "\n  ".join(errors)
        )
    return sym_count, sigs_checked, anchors_checked, snippets_checked


def main() -> int:
    try:
        symbols, sigs, anchors, snippets = check_docs()
    except ValueError as err:
        sys.stderr.write(f"error: {err}\n")
        return 1
    print(
        f"[ok] Docs/AST contracts: symbols={symbols}, signatures={sigs}, "
        f"anchors={anchors}, snippets={snippets}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
