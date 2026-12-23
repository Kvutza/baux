"""Lean proof-hole scanner and extraction seal verification."""

from __future__ import annotations

import sys
import tomllib
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from digest import filedigest, treedigest

FORBIDDEN_LEAN = frozenset({"sorry", "admit", "axiom", "implemented_by", "unsafe"})

PIN_CHECKS: tuple[tuple[str, str, tuple[str, ...], str], ...] = (
    (
        "artifact_manifest aeneas_float_patch_sha256",
        "manifest",
        ("source_bindings", "aeneas_float_patch_sha256"),
        "research/extraction/aeneas-float.patch",
    ),
)

TREE_CHECKS: tuple[tuple[str, str], ...] = (
    ("local_baux_src_tree_sha256", "rust/crates/baux/src"),
    ("local_semantics_src_tree_sha256", "rust/crates/baux/semantics/src"),
    ("local_neighbor_index_src_tree_sha256", "rust/crates/baux/neighbor-index/src"),
)


def file_sha256(path: Path) -> str:
    return filedigest(path).hex


def tree_sha256(directory: Path) -> str:
    """Canonical tree digest via tools.digest (values unchanged)."""
    return treedigest(directory).hex


def nested_str(doc: dict[str, Any], keys: tuple[str, ...]) -> str | None:
    cur: Any = doc
    for key in keys:
        if not isinstance(cur, dict) or key not in cur:
            return None
        cur = cur[key]
    return cur if isinstance(cur, str) else None


def _skipstr(src: str, i: int, line: int) -> tuple[int, int]:
    n = len(src)
    while i < n:
        ch = src[i]
        if ch == "\\" and i + 1 < n:
            line += src[i + 1] == "\n"
            i += 2
            continue
        if ch == "\n":
            line += 1
        i += 1
        if ch == '"':
            return i, line
    return i, line


def _skipblock(src: str, i: int, line: int) -> tuple[int, int]:
    n = len(src)
    depth = 1
    while i < n and depth > 0:
        pair = src[i : i + 2]
        if pair == "/-":
            depth += 1
            i += 2
        elif pair == "-/":
            depth -= 1
            i += 2
        else:
            line += src[i] == "\n"
            i += 1
    return i, line


def _readident(src: str, i: int) -> tuple[int, str]:
    n = len(src)
    start = i
    while i < n and src[i].isascii() and (src[i].isalnum() or src[i] in "_."):
        i += 1
    return i, src[start:i]


def _scanident(src: str, i: int, line: int, holes: list[tuple[int, str]]) -> int:
    end, ident = _readident(src, i)
    if ident in FORBIDDEN_LEAN:
        holes.append((line, ident))
    return end


def lean_holes(src: str) -> list[tuple[int, str]]:
    """Return forbidden Lean proof-hole tokens outside comments and strings."""
    n, i, line = len(src), 0, 1
    holes: list[tuple[int, str]] = []
    while i < n:
        ch = src[i]
        if ch == "\n":
            line += 1
            i += 1
        elif src[i : i + 2] == "--":
            end = src.find("\n", i + 2)
            i = n if end < 0 else end
        elif src[i : i + 2] == "/-":
            i, line = _skipblock(src, i + 2, line)
        elif ch == '"':
            i, line = _skipstr(src, i + 1, line)
        elif ch.isascii() and (ch.isalpha() or ch == "_"):
            i = _scanident(src, i, line, holes)
        else:
            i += 1
    return holes


def _checkproofs(lean_dir: Path) -> int:
    checked = 0
    proof_errors: list[str] = []
    for path in sorted(lean_dir.rglob("*.lean")):
        rel = path.relative_to(lean_dir).as_posix()
        if rel.startswith(".lake/"):
            continue
        checked += 1
        for line_no, kw in lean_holes(path.read_text(encoding="utf-8")):
            proof_errors.append(
                f"research/lean/{rel}:{line_no}: forbidden `{kw}` token"
            )
    if proof_errors:
        joined = "\n  ".join(proof_errors)
        raise RuntimeError(f"Lean proof hygiene violation(s):\n  {joined}")
    return checked


def _checkpins(root: Path, docs: dict[str, dict[str, Any]]) -> list[str]:
    hard_errors: list[str] = []
    for label, doc_key, keys, rel_file in PIN_CHECKS:
        expected = nested_str(docs[doc_key], keys)
        if expected is None:
            hard_errors.append(f"{label}: missing field in manifest")
            continue
        actual = file_sha256(root / rel_file)
        if actual != expected:
            hard_errors.append(
                f"{label} mismatch vs {rel_file} (expected {expected}, actual {actual})"
            )
    return hard_errors


def _checkstale(
    root: Path, box_doc: dict[str, Any], man_doc: dict[str, Any]
) -> list[str]:
    warnings: list[str] = []
    local_exp = nested_str(box_doc, ("local", "source_sha256"))
    if local_exp is not None:
        local_act = file_sha256(root / "rust/crates/baux/semantics/src/random.rs")
        if local_act != local_exp:
            warnings.append(
                "box.toml local.source_sha256 differs from "
                "rust/crates/baux/semantics/src/random.rs "
                f"({local_exp[:12]} vs {local_act[:12]})"
            )
    for key, rel_dir in TREE_CHECKS:
        expected = nested_str(man_doc, ("source_bindings", key))
        if expected is not None:
            actual = tree_sha256(root / rel_dir)
            if actual != expected:
                warnings.append(
                    f"artifact_manifest.source_bindings.{key} differs from {rel_dir} "
                    f"({expected[:12]} vs {actual[:12]})"
                )
    return warnings


def _benchfiles(bench_dir: Path, setups_dir: Path) -> list[Path]:
    cores = [bench_dir / core for core in ("Template.lean", "Audit.lean")]
    return [p for p in cores if p.is_file()] + sorted(setups_dir.glob("*.lean"))


def _checkseal(path: Path, rel: str, sealed: dict[str, Any]) -> str | None:
    exp = sealed.get(rel)
    if not isinstance(exp, str):
        return (
            f"bench_seals.toml missing seal for `{rel}` "
            "(run `python3 admin/ops/bench_discover.py reseal`)"
        )
    act = file_sha256(path)
    if act != exp:
        return (
            f"sealed benchmark setup mutated: `{rel}` "
            f"(sealed {exp[:12]} vs actual {act[:12]})"
        )
    return None


def _checkbench(root: Path) -> tuple[list[str], int]:
    """Verify SHA-256 seals on Bench/Template, Audit, and Setups/*.lean."""
    bench_dir = root / "research/lean/BauxResearch/Bench"
    setups_dir = bench_dir / "Setups"
    if not bench_dir.is_dir():
        return ["missing research/lean/BauxResearch/Bench"], 0
    if not setups_dir.is_dir():
        return ["missing research/lean/BauxResearch/Bench/Setups"], 0
    seal_path = root / "research/extraction/bench_seals.toml"
    if not seal_path.is_file():
        return ["missing research/extraction/bench_seals.toml for Bench/Setups"], 0
    doc = tomllib.loads(seal_path.read_text(encoding="utf-8"))
    sealed = doc.get("seals", {})
    if not isinstance(sealed, dict):
        return ["bench_seals.toml: invalid [seals] table"], 0
    errors: list[str] = []
    rel_seen: set[str] = set()
    for path in _benchfiles(bench_dir, setups_dir):
        rel = path.relative_to(root).as_posix()
        rel_seen.add(rel)
        if err := _checkseal(path, rel, sealed):
            errors.append(err)
    errors.extend(
        f"bench_seals.toml has stale entry `{rel}`"
        for rel in sorted(set(sealed.keys()) - rel_seen)
    )
    return errors, len(rel_seen)


def check_lean(root: Path, *, strict_extraction: bool) -> tuple[int, int]:
    lean_dir = root / "research/lean"
    if not lean_dir.is_dir():
        raise RuntimeError("missing research/lean directory")
    checked = _checkproofs(lean_dir)
    box_doc = tomllib.loads(
        (root / "research/extraction/box.toml").read_text(encoding="utf-8")
    )
    man_doc = tomllib.loads(
        (root / "research/extraction/artifact_manifest.toml").read_text(
            encoding="utf-8"
        )
    )
    hard_errors = _checkpins(root, {"box": box_doc, "manifest": man_doc})
    bench_errors, bench_count = _checkbench(root)
    hard_errors.extend(bench_errors)
    stale_warnings = _checkstale(root, box_doc, man_doc)
    if stale_warnings and strict_extraction:
        hard_errors.extend(stale_warnings)
    elif stale_warnings:
        for warn in stale_warnings:
            print(
                "[warn] extraction binding stale "
                f"(run `./baux research site` to re-seal): {warn}"
            )
    if hard_errors:
        joined = "\n  ".join(hard_errors)
        raise RuntimeError(f"Extraction integrity violation(s):\n  {joined}")
    return checked, len(PIN_CHECKS) + bench_count
