"""Verification routines for `tests/test_pages.py`."""

from __future__ import annotations

import ast
import inspect
import re
import shutil
from collections.abc import Callable
from pathlib import Path

_HTML_FAIL_CASES: tuple[tuple[str, str, str, str], ...] = (
    (
        "unsafe_inline_csp",
        "script-src 'self'",
        "script-src 'self' 'unsafe-inline'",
        "unsafe-inline",
    ),
    (
        "unsafe_eval_csp",
        "script-src 'self'",
        "script-src 'self' 'unsafe-eval'",
        "unsafe-eval",
    ),
    ("inline_script", "</body>", "<script>alert(1)</script></body>", "<script>"),
    (
        "javascript_href",
        "https://github.com/Kvutza/baux",
        "javascript:alert(1)",
        "javascript:",
    ),
    ("missing_noreferrer", 'rel="noopener noreferrer"', 'rel="noopener"', "noreferrer"),
    ("inline_onclick", "<body>", '<body onclick="alert(1)">', "onclick"),
    (
        "cleartext_http_link",
        "https://github.com/Kvutza/baux",
        "http://github.com/Kvutza/baux",
        "http://",
    ),
    (
        "svg_data_uri",
        "</body>",
        '<img src="data:image/svg+xml;base64,PHN2Zz48L3N2Zz4=" /></body>',
        "data:",
    ),
    (
        "worker_wildcard_rejected",
        "script-src 'self';",
        "script-src 'self' 'wasm-unsafe-eval'; worker-src *;",
        "worker-src",
    ),
)

_HTML_PASS_CASES: tuple[tuple[str, str, str], ...] = (
    (
        "png_data_uri_allowed",
        "</body>",
        '<img src="data:image/png;base64,iVBORw0KGgo=" alt="ok" /></body>',
    ),
    (
        "wasm_unsafe_eval_allowed",
        "script-src 'self';",
        "script-src 'self' 'wasm-unsafe-eval'; worker-src 'self';",
    ),
)

_FILE_FAIL_CASES: tuple[tuple[str, str, str, str], ...] = (
    ("tampered_js", "assets/baux_ui.js", "console.log('tampered!');\n", "sha384"),
    ("sourcemap_leak", "assets/baux_ui.js.map", "{}", "forbidden file type"),
    ("xml_build_leak", "baux-0001.xml", "<tree/>", "forbidden file type"),
    ("xsl_build_leak", "tree.xsl", "<xsl:stylesheet/>", "forbidden file type"),
    ("dotenv_leak", ".env", "SECRET=1\n", "forbidden file type"),
    (
        "local_path_leak",
        "assets/leak.txt",
        "built from " + "/Users/" + "alice/project\n",
        "/Users/",
    ),
    (
        "runner_path_leak",
        "assets/leak.txt",
        "built from " + "/home/runner/" + "work/baux\n",
        "/home/runner/",
    ),
)


def check_pages(dest: Path) -> None:
    assert not (dest / "forest").exists()
    assert not list(dest.rglob("*.xml")) and not list(dest.rglob("*.xsl"))
    for page in dest.glob("*.html"):
        content = page.read_text(encoding="utf-8")
        assert "background-color:red" not in content, page
        assert 'id="docs-nav"' in content, page
        assert 'id="docs-search"' in content, page
        assert 'id="main-content"' in content, page

    assert (dest / "repl.html").is_file() and (dest / "simulation.html").is_file()
    assert not (dest / "explorer.html").exists()
    assert not (dest / "playground.html").exists()
    assert 'id="py-playground-root"' in (dest / "repl.html").read_text(encoding="utf-8")
    sim_text = (dest / "simulation.html").read_text(encoding="utf-8")
    assert 'id="tokamak-cad-simulation"' in sim_text
    assert 'id="ocaml-bench-simulation"' in sim_text


def check_chrome(dest: Path) -> None:
    index_text = (dest / "index.html").read_text(encoding="utf-8")
    masthead_match = re.search(
        r'<header[^>]*class="[^"]*masthead[^"]*"[^>]*>(.*?)</header>',
        index_text,
        re.DOTALL,
    )
    assert masthead_match is not None
    masthead = masthead_match.group(1)
    for required in ("simulation.html", "Examples", "repl.html", "REPL"):
        assert required in masthead
    assert "pypi.org" not in masthead and "crates.io" not in masthead

    footer_match = re.search(
        r'<footer[^>]*class="[^"]*docs-footer[^"]*"[^>]*>(.*?)</footer>',
        index_text,
        re.DOTALL,
    )
    assert footer_match is not None
    footer = footer_match.group(1)
    assert "pypi.org" in footer and "crates.io" in footer

    quickstart_text = (dest / "quickstart.html").read_text(encoding="utf-8")
    assert "cargo add baux" in quickstart_text and "pip install baux" in quickstart_text
    css_text = (dest / "style.css").read_text(encoding="utf-8")
    assert "calc(100% + 22px)" not in css_text
    assert "grid-template-columns: minmax(0, 1fr) 248px" in css_text


def _checkannotations(
    name: str, fn_node: ast.FunctionDef, actual: inspect.Signature
) -> None:
    args = fn_node.args
    parameters = actual.parameters
    for param in args.posonlyargs + args.args + args.kwonlyargs:
        annotation = parameters[param.arg].annotation
        if isinstance(annotation, str):
            assert param.annotation is not None, (name, param.arg)
            assert ast.unparse(param.annotation) == ast.unparse(
                ast.parse(annotation, mode="eval").body
            ), (name, param.arg)
    if isinstance(actual.return_annotation, str):
        assert fn_node.returns is not None, name
        assert ast.unparse(fn_node.returns) == ast.unparse(
            ast.parse(actual.return_annotation, mode="eval").body
        ), name


def _checkdefaults(
    name: str, args: ast.arguments, parameters: dict[str, inspect.Parameter]
) -> None:
    keyword_only = [a.arg for a in args.kwonlyargs]
    assert keyword_only == [
        p.name for p in parameters.values() if p.kind == p.KEYWORD_ONLY
    ], name
    defaults = (
        dict(
            zip(
                [a.arg for a in args.args][-len(args.defaults) :],
                args.defaults,
                strict=True,
            )
        )
        if args.defaults
        else {}
    )
    defaults.update(zip(keyword_only, args.kw_defaults, strict=True))
    for param in parameters.values():
        if param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD):
            continue
        node = defaults.get(param.name)
        assert (node is None) == (param.default is param.empty), (name, param.name)
        if isinstance(node, (ast.Constant, ast.UnaryOp)):
            assert ast.literal_eval(node) == param.default, (name, param.name)


def check_signature(name: str, signature: str, baux_mod, transforms_mod) -> None:
    declaration = signature.strip().replace(f"baux.{name}", "def documented", 1)
    fn_node = ast.parse(f"{declaration}:\n    pass").body[0]
    assert isinstance(fn_node, ast.FunctionDef)
    args = fn_node.args
    documented = [a.arg for a in args.posonlyargs + args.args]
    if args.vararg:
        documented.append(args.vararg.arg)
    documented.extend(a.arg for a in args.kwonlyargs)
    if args.kwarg:
        documented.append(args.kwarg.arg)
    fn = transforms_mod.enn if name == "enn" else getattr(baux_mod, name)
    actual = inspect.signature(fn)
    parameters = dict(actual.parameters)
    assert documented == list(parameters), (name, documented, list(parameters))
    _checkannotations(name, fn_node, actual)
    _checkdefaults(name, args, parameters)


def _freshcase(base: Path, tmpdir: Path, name: str) -> Path:
    case_dir = tmpdir / name
    shutil.copytree(base, case_dir)
    return case_dir


def check_security(
    base: Path,
    tmpdir: Path,
    *,
    stamp_sri: Callable[[Path], None],
    check_security: Callable[[Path], None],
    assert_fails: Callable[[Path, str], None],
) -> None:
    stamped_once = (base / "index.html").read_text(encoding="utf-8")
    assert 'integrity="sha384-' in stamped_once
    for asset_name in (
        "style.css?v=",
        "katex.min.css?v=",
        "forester.js?v=",
        "assets/baux_ui.js?v=",
    ):
        assert asset_name in stamped_once, f"Expected ?v= cache-buster on {asset_name}"
    stamp_sri(base)
    assert (base / "index.html").read_text(encoding="utf-8") == stamped_once
    check_security(base)

    c1 = _freshcase(base, tmpdir, "missing_csp")
    (c1 / "index.html").write_text(
        re.sub(r"<meta[^>]*Content-Security-Policy[^>]*>", "", stamped_once),
        encoding="utf-8",
    )
    assert_fails(c1, "Content-Security-Policy")

    for name, old, new, expected in _HTML_FAIL_CASES:
        case_dir = _freshcase(base, tmpdir, name)
        (case_dir / "index.html").write_text(
            stamped_once.replace(old, new), encoding="utf-8"
        )
        assert_fails(case_dir, expected)

    for name, rel_path, content, expected in _FILE_FAIL_CASES:
        case_dir = _freshcase(base, tmpdir, name)
        (case_dir / rel_path).write_text(content, encoding="utf-8")
        assert_fails(case_dir, expected)

    for name, old, new in _HTML_PASS_CASES:
        case_dir = _freshcase(base, tmpdir, name)
        (case_dir / "index.html").write_text(
            stamped_once.replace(old, new), encoding="utf-8"
        )
        check_security(case_dir)
