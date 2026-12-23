"""Verify WebGPU ABI alignment, Lean proof seals, and workspace parity."""

from __future__ import annotations

import re
import sys
import tomllib
from pathlib import Path

_ADMIN = str(Path(__file__).resolve().parents[1])
if _ADMIN not in sys.path:
    sys.path.insert(0, _ADMIN)

from tools.lockparity import checks as lockchecks
from tools.seals_lean import (
    FORBIDDEN_LEAN,
    PIN_CHECKS,
    TREE_CHECKS,
    check_lean,
    file_sha256,
    lean_holes,
    nested_str,
    tree_sha256,
)

__all__ = [
    "FORBIDDEN_LEAN",
    "PIN_CHECKS",
    "TREE_CHECKS",
    "check_lean",
    "check_parity",
    "check_webgpu",
    "file_sha256",
    "lean_holes",
    "main",
    "nested_str",
    "scan_js",
    "scan_rust",
    "scan_stubs",
    "tree_sha256",
    "verify_all",
]

_RUST_EXTERN_RE = re.compile(
    r"pub\s+fn\s+(bauxgpu_[A-Za-z0-9_]+)\s*\(([^)]*)\)\s*(?:->\s*([^;]+?))?\s*;"
)
_JS_SIG_RE = re.compile(r"\b(bauxgpu_[A-Za-z0-9_]+)\.sig\s*=\s*['\"]([^'\"]+)['\"]")
_STUB_SIG_RE = re.compile(
    r"\b(bauxgpu_[A-Za-z0-9_]+)\s*:\s*makeStub\(\s*['\"]([^'\"]+)['\"]"
)
_TOOL_REF_RE = re.compile(r"admin/tools/([A-Za-z0-9_.-]+)")


def _emsig(ty: str) -> str:
    clean = ty.strip()
    if clean == "()":
        return "v"
    if clean == "f32":
        return "f"
    if clean == "f64":
        return "d"
    if clean in {"i64", "u64"}:
        return "j"
    return "i"


def scan_rust(rust_src: str) -> dict[str, str]:
    clean = " ".join(line.split("//", 1)[0] for line in rust_src.splitlines())
    symbols: dict[str, str] = {}
    for match in _RUST_EXTERN_RE.finditer(clean):
        name, params, ret = match.group(1), match.group(2), match.group(3)
        sig = [_emsig(ret) if ret else "v"]
        for param in params.split(","):
            piece = param.strip()
            if not piece:
                continue
            if ":" not in piece:
                raise ValueError(f"malformed param '{piece}' in {name}")
            _, ty = piece.split(":", 1)
            sig.append(_emsig(ty))
        symbols[name] = "".join(sig)
    if not symbols:
        raise ValueError("no `pub fn bauxgpu_*` externs parsed from webgpu.rs")
    return symbols


def scan_js(js_src: str) -> dict[str, str]:
    return {m.group(1): m.group(2) for m in _JS_SIG_RE.finditer(js_src)}


def scan_stubs(py_src: str) -> dict[str, str]:
    return {m.group(1): m.group(2) for m in _STUB_SIG_RE.finditer(py_src)}


def check_webgpu(root: Path) -> int:
    rust_src = (root / "rust/crates/baux/src/webgpu.rs").read_text(encoding="utf-8")
    js_src = (root / "forest/theme/repl_worker.js").read_text(encoding="utf-8")
    test_src = (root / "tests/test_repl.py").read_text(encoding="utf-8")

    rust_syms = scan_rust(rust_src)
    js_sigs = scan_js(js_src)
    test_stubs = scan_stubs(test_src)

    errors: list[str] = []
    for name, rust_sig in sorted(rust_syms.items()):
        if f"function {name}(" not in js_src:
            errors.append(f"repl_worker.js: missing `function {name}(...)`")
        if f"mod.{name} = {name}" not in js_src:
            errors.append(f"repl_worker.js: missing `mod.{name} = {name}` registration")
        js_sig = js_sigs.get(name)
        if js_sig is None:
            errors.append(f"repl_worker.js: missing `{name}.sig`")
        elif js_sig != rust_sig:
            errors.append(
                f"ABI mismatch for {name}: webgpu.rs={rust_sig!r} "
                f"vs repl_worker.js={js_sig!r}"
            )
        stub_sig = test_stubs.get(name)
        if stub_sig is None:
            errors.append(f"tests/test_repl.py: missing stub for `{name}`")
        elif stub_sig != rust_sig:
            errors.append(
                f"ABI mismatch for {name}: webgpu.rs={rust_sig!r} "
                f"vs test_repl.py={stub_sig!r}"
            )
    errors.extend(
        f"repl_worker.js defines `{extra}.sig` absent from webgpu.rs"
        for extra in sorted(js_sigs.keys() - rust_syms.keys())
    )
    errors.extend(
        f"tests/test_repl.py stubs `{extra}` absent from webgpu.rs"
        for extra in sorted(test_stubs.keys() - rust_syms.keys())
    )

    if errors:
        joined = "\n  ".join(errors)
        raise RuntimeError(f"WebGPU 3-way ABI verification failed:\n  {joined}")
    return len(rust_syms)


def _checkmembers(root: Path, members: list[str], targets_text: str) -> list[str]:
    errors: list[str] = []
    for member in members:
        if not (root / member / "Cargo.toml").is_file():
            errors.append(f"workspace member `{member}` missing Cargo.toml")
            continue
        if member.startswith("rust/crates/"):
            stem = member.rsplit("/", 1)[1].replace("-", "_").upper()
            if f"{stem}_PROGRAMS = [" not in targets_text:
                errors.append(
                    f"admin/targets.bzl missing `{stem}_PROGRAMS` for `{member}`; "
                    "run admin/tools/build-parity --sync"
                )
    return errors


def _checktools(root: Path) -> list[str]:
    errors: list[str] = []
    checked_tools: set[str] = set()
    for rel in ("admin/targets.bzl", "rust/crates/tooling/src/bin/build-graph.rs"):
        path = root / rel
        if not path.is_file():
            errors.append(f"missing build metadata file `{rel}`")
            continue
        for match in _TOOL_REF_RE.finditer(path.read_text(encoding="utf-8")):
            tool = match.group(1)
            if tool in checked_tools:
                continue
            checked_tools.add(tool)
            if not (root / "admin/tools" / tool).exists():
                errors.append(f"{rel} references missing tool `admin/tools/{tool}`")
    return errors


def check_parity(root: Path) -> int:
    cargo_doc = tomllib.loads((root / "Cargo.toml").read_text(encoding="utf-8"))
    targets_text = (root / "admin/targets.bzl").read_text(encoding="utf-8")

    errors: list[str] = []
    edition = nested_str(cargo_doc, ("workspace", "package", "edition"))
    if edition is None:
        raise RuntimeError("Cargo.toml missing [workspace.package].edition")
    if f'RUST_EDITION = "{edition}"' not in targets_text:
        errors.append(
            f"admin/targets.bzl RUST_EDITION disagrees with Cargo.toml ({edition}); "
            "run admin/tools/build-parity --sync"
        )
    lints = cargo_doc.get("workspace", {}).get("lints", {})
    if "rust" not in lints or "clippy" not in lints:
        errors.append(
            "Cargo.toml must define [workspace.lints.rust] and [workspace.lints.clippy]"
        )
    members = cargo_doc.get("workspace", {}).get("members", [])
    errors.extend(_checkmembers(root, members, targets_text))
    errors.extend(_checktools(root))
    if errors:
        joined = "\n  ".join(errors)
        raise RuntimeError(
            f"Build-parity / workspace lint verification failed:\n  {joined}"
        )
    return len(members)


def verify_all(root: Path, *, strict_extraction: bool = False) -> None:
    webgpu_count = check_webgpu(root)
    lean_files, pin_count = check_lean(root, strict_extraction=strict_extraction)
    lock_errors = lockchecks(root)
    if lock_errors:
        joined = "\n  ".join(lock_errors)
        raise RuntimeError(f"Lock parity/freshness violation(s):\n  {joined}")
    crate_count = check_parity(root)
    print(
        f"[ok] Seals: webgpu_abi={webgpu_count} syms, "
        f"lean={lean_files} files ({pin_count} seals), crates={crate_count}."
    )


def main(argv: list[str] | None = None) -> int:
    # Hand-parsed on purpose: check.rs and bench_discover invoke this script
    # under bare python3, so it stays zero-dependency (no argparse, no click).
    args = list(sys.argv[1:] if argv is None else argv)
    root = Path(".")
    strict = False
    idx = 0
    while idx < len(args):
        arg = args[idx]
        if arg == "--root" and idx + 1 < len(args):
            root = Path(args[idx + 1])
            idx += 2
            continue
        if arg == "--strict-extraction":
            strict = True
            idx += 1
            continue
        print(
            f"error: unknown argument {arg} "
            "(usage: verify_seals.py [--root DIR] [--strict-extraction])",
            file=sys.stderr,
        )
        return 2
    try:
        verify_all(root, strict_extraction=strict)
    except (RuntimeError, ValueError, OSError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
