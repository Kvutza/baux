"""Static AST and PyO3 signature scanners for `verify_docs`."""

from __future__ import annotations

import ast
import os
import re
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PYTHON_PKG = ROOT / "python" / "baux"
PYO3_DIR = ROOT / "rust" / "crates" / "baux-py" / "src"

_PYO3_FN_RE = re.compile(
    r'#\[pyfunction(?:\(\s*name\s*=\s*"([^"]+)"\s*\))?\]'
    r"(?:\s*#\[pyo3\(\s*signature\s*=\s*\(([^)]*)\)\s*\)\])?"
    r"\s*pub\s+fn\s+(\w+)\s*\((.*?)\)\s*(?:->|\{)",
    flags=re.DOTALL,
)


@dataclass(frozen=True)
class CallableSig:
    """Extracted callable parameter layout from Python AST or PyO3 Rust."""

    source: str
    lineno: int
    params: list[str]
    kwonly: list[str]
    has_default: dict[str, bool] | None
    kind: str  # "py_def" | "dataclass" | "pyo3"


def func_sig(
    source: str, lineno: int, args: ast.arguments, *, drop_self: bool, kind: str
) -> CallableSig:
    pos = args.posonlyargs + args.args
    if drop_self and pos and pos[0].arg in ("self", "cls"):
        pos = pos[1:]
    params = [a.arg for a in pos]
    if args.vararg:
        params.append(args.vararg.arg)
    kwonly = [a.arg for a in args.kwonlyargs]
    params.extend(kwonly)
    if args.kwarg:
        params.append(args.kwarg.arg)
    pos_names = [a.arg for a in pos]
    defaults_map: dict[str, bool] = dict.fromkeys(pos_names, False)
    if args.defaults:
        for arg_name in pos_names[-len(args.defaults) :]:
            defaults_map[arg_name] = True
    for kw_arg, kw_def in zip(args.kwonlyargs, args.kw_defaults, strict=True):
        defaults_map[kw_arg.arg] = kw_def is not None
    return CallableSig(
        source=source,
        lineno=lineno,
        params=params,
        kwonly=kwonly,
        has_default=defaults_map,
        kind=kind,
    )


def is_dataclass(cls: ast.ClassDef) -> bool:
    for dec in cls.decorator_list:
        target = dec.func if isinstance(dec, ast.Call) else dec
        if isinstance(target, ast.Name) and target.id == "dataclass":
            return True
        if isinstance(target, ast.Attribute) and target.attr == "dataclass":
            return True
    return False


def dataclass_sig(source: str, cls: ast.ClassDef) -> CallableSig:
    params: list[str] = []
    defaults_map: dict[str, bool] = {}
    for stmt in cls.body:
        if not (isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name)):
            continue
        if (
            isinstance(stmt.annotation, ast.Subscript)
            and isinstance(stmt.annotation.value, ast.Name)
            and stmt.annotation.value.id == "ClassVar"
        ):
            continue
        name = stmt.target.id
        params.append(name)
        defaults_map[name] = stmt.value is not None
    return CallableSig(
        source=source,
        lineno=cls.lineno,
        params=params,
        kwonly=[],
        has_default=defaults_map,
        kind="dataclass",
    )


def module_name(rel: str) -> str:
    stem = rel.removesuffix(".py")
    if stem.endswith("/__init__"):
        stem = stem[: -len("/__init__")]
    return stem.removeprefix("python/").replace("/", ".")


def _storesig(
    sigs: dict[str, list[CallableSig]],
    mod_sigs: dict[tuple[str, str], list[CallableSig]],
    mod: str,
    name: str,
    sig: CallableSig,
) -> None:
    sigs.setdefault(name, []).append(sig)
    mod_sigs.setdefault((mod, name), []).append(sig)


def _recordclass(
    rel: str,
    mod: str,
    node: ast.ClassDef,
    sigs: dict[str, list[CallableSig]],
    mod_sigs: dict[tuple[str, str], list[CallableSig]],
) -> None:
    init_fn = next(
        (
            item
            for item in node.body
            if isinstance(item, ast.FunctionDef) and item.name == "__init__"
        ),
        None,
    )
    if init_fn is not None:
        sig = func_sig(rel, node.lineno, init_fn.args, drop_self=True, kind="py_def")
        _storesig(sigs, mod_sigs, mod, node.name, sig)
    elif is_dataclass(node):
        _storesig(sigs, mod_sigs, mod, node.name, dataclass_sig(rel, node))
    for item in node.body:
        if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
            msig = func_sig(rel, item.lineno, item.args, drop_self=True, kind="py_def")
            _storesig(sigs, mod_sigs, mod, f"{node.name}.{item.name}", msig)


def _scanfile(
    path: Path,
    sigs: dict[str, list[CallableSig]],
    mod_sigs: dict[tuple[str, str], list[CallableSig]],
    aliases: list[tuple[str, str, str]],
) -> None:
    rel = str(path.relative_to(ROOT)).replace(os.sep, "/")
    mod = module_name(rel)
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=rel)
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            sig = func_sig(rel, node.lineno, node.args, drop_self=False, kind="py_def")
            _storesig(sigs, mod_sigs, mod, node.name, sig)
        elif isinstance(node, ast.ClassDef):
            _recordclass(rel, mod, node, sigs, mod_sigs)
        elif (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and isinstance(node.value, ast.Name)
        ):
            aliases.append((mod, node.targets[0].id, node.value.id))


def scan_python() -> tuple[
    dict[str, list[CallableSig]],
    dict[tuple[str, str], list[CallableSig]],
]:
    """Build global and `(module, name)` AST signature maps for `python/baux`."""
    sigs: dict[str, list[CallableSig]] = {}
    mod_sigs: dict[tuple[str, str], list[CallableSig]] = {}
    aliases: list[tuple[str, str, str]] = []
    for path in sorted(PYTHON_PKG.rglob("*.py")):
        _scanfile(path, sigs, mod_sigs, aliases)
    for mod, alias_name, target in aliases:
        target_sigs = mod_sigs.get((mod, target)) or sigs.get(target)
        if target_sigs:
            mod_sigs.setdefault((mod, alias_name), list(target_sigs))
            sigs.setdefault(alias_name, list(target_sigs))
    return sigs, mod_sigs


def pyo3_tokens(sig_text: str) -> tuple[list[str], list[str], dict[str, bool]]:
    params: list[str] = []
    kwonly: list[str] = []
    has_default: dict[str, bool] = {}
    after_star = False
    for raw in sig_text.split(","):
        tok = raw.strip()
        if not tok:
            continue
        if tok == "*":
            after_star = True
            continue
        if tok.startswith("**"):
            name = tok[2:].strip()
            params.append(name)
            has_default[name] = False
            continue
        if tok.startswith("*"):
            name = tok[1:].strip()
            params.append(name)
            has_default[name] = False
            after_star = True
            continue
        name, has_eq, _ = tok.partition("=")
        name = name.strip()
        params.append(name)
        if after_star:
            kwonly.append(name)
        has_default[name] = bool(has_eq)
    return params, kwonly, has_default


def _rustparams(rust_args: str) -> list[str]:
    params: list[str] = []
    for arg in rust_args.split(","):
        piece = arg.strip()
        if not piece or ":" not in piece:
            continue
        pname, pty = (part.strip() for part in piece.split(":", 1))
        if pty.startswith("Python<") or pname == "py":
            continue
        params.append(pname.lstrip("_"))
    return params


def _parsepyo3(rel: str, text: str, match: re.Match[str]) -> tuple[str, CallableSig]:
    py_name = match.group(1) or match.group(3)
    sig_attr, rust_args = match.group(2), match.group(4)
    lineno = text[: match.start()].count("\n") + 1
    if sig_attr is not None:
        params, kwonly, has_default = pyo3_tokens(sig_attr)
        return py_name, CallableSig(rel, lineno, params, kwonly, has_default, "pyo3")
    return py_name, CallableSig(rel, lineno, _rustparams(rust_args), [], None, "pyo3")


def scan_pyo3() -> dict[str, list[CallableSig]]:
    """Extract `#[pyfunction]` and `#[pyclass]` `#[new]` signatures from `baux-py`."""
    sigs: dict[str, list[CallableSig]] = {}
    for path in sorted(PYO3_DIR.rglob("*.rs")):
        rel = str(path.relative_to(ROOT)).replace(os.sep, "/")
        text = path.read_text(encoding="utf-8")
        for match in _PYO3_FN_RE.finditer(text):
            py_name, sig = _parsepyo3(rel, text, match)
            sigs.setdefault(py_name, []).append(sig)
    return sigs


def parse_pre(sym: str, pre: str) -> tuple[list[str], list[str], dict[str, bool]]:
    short = sym.split(".", 1)[1]
    decl = pre.replace(f"baux.{short}", "def documented", 1)
    fn_node = ast.parse(f"{decl}:\n    pass").body[0]
    assert isinstance(fn_node, ast.FunctionDef)
    parsed = func_sig("doc", 1, fn_node.args, drop_self=False, kind="doc")
    assert parsed.has_default is not None
    return parsed.params, parsed.kwonly, parsed.has_default


def _balanceend(text: str, start: int) -> tuple[int, int]:
    depth = 1
    cur = start
    while cur < len(text) and depth > 0:
        ch = text[cur]
        depth += (ch == "{") - (ch == "}")
        cur += 1
    return cur, depth


def pre_blocks(text: str) -> list[tuple[int, str]]:
    r"""Extract brace-balanced `\pre{...}` blocks as `(start_line, body)`."""
    blocks: list[tuple[int, str]] = []
    idx = 0
    marker = "\\pre{"
    while (pos := text.find(marker, idx)) >= 0:
        start = pos + len(marker)
        cur, depth = _balanceend(text, start)
        lineno = text[:pos].count("\n") + 1
        if depth == 0:
            blocks.append((lineno, text[start : cur - 1]))
            idx = cur
        else:
            blocks.append((lineno, text[start:]))
            break
    return blocks


def root_exports() -> set[str]:
    init_ast = ast.parse((PYTHON_PKG / "__init__.py").read_text(encoding="utf-8"))
    exports: set[str] = set()
    for node in init_ast.body:
        val = None
        if (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id == "__all__"
        ) or (
            isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "__all__" for t in node.targets)
        ):
            val = node.value
        if isinstance(val, (ast.List, ast.Tuple)):
            exports.update(
                elt.value
                for elt in val.elts
                if isinstance(elt, ast.Constant) and isinstance(elt.value, str)
            )
    return exports
