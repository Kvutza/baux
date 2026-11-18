"""Unit test for two-view GitHub Pages bundle verification and generation."""

import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from tests.pages_audit import (
    check_chrome,
    check_pages,
    check_signature,
)
from tests.pages_audit import (
    check_security as audit_security,
)

ROOT = Path(__file__).resolve().parent.parent


def _baux(*args: str) -> None:
    raw_bin = os.environ.get("BAUX_BIN", "").strip() or str(ROOT / "baux")
    bin_path = Path(raw_bin)
    if not bin_path.is_absolute():
        if (ROOT / bin_path).exists():
            bin_path = (ROOT / bin_path).resolve()
        elif (Path.cwd() / bin_path).exists():
            bin_path = (Path.cwd() / bin_path).resolve()
        else:
            bin_path = (ROOT / bin_path).resolve()
    proc = subprocess.run(
        [str(bin_path), *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        msg = (proc.stderr or proc.stdout or f"baux {' '.join(args)} failed").strip()
        raise RuntimeError(msg)


def assemble_bundle(dest: Path) -> None:
    _baux("pages", "build", "--bundle-dir", str(dest))


def stamp_sri(dest: Path) -> None:
    _baux("pages", "stamp-sri", "--bundle-dir", str(dest))


def verify_bundle(dest: Path) -> None:
    _baux("pages", "check", "--bundle-dir", str(dest))


def check_security(dest: Path) -> None:
    _baux("pages", "check", "--bundle-dir", str(dest), "--security-only")


_VALID_CSP = (
    "default-src 'none'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data:; font-src 'self'; connect-src 'self'; "
    "base-uri 'self'; form-action 'none'"
)


def test_citations():
    trees = ROOT / "forest" / "trees"
    references = (trees / "baux-0002.tree").read_text(encoding="utf-8")
    defined = set(re.findall(r"\\strong\{\[([^]]+)\]\}", references))
    used = set()
    for tree in trees.glob("*.tree"):
        used.update(re.findall(r"\[\[([^]]+)\]\]", tree.read_text(encoding="utf-8")))
    assert used <= defined, f"Undefined citations: {sorted(used - defined)}"


def test_bundle():
    with tempfile.TemporaryDirectory() as tmpdir:
        dest = Path(tmpdir)
        (dest / "stale.xml").write_text("<stale/>", encoding="utf-8")
        assemble_bundle(dest)
        verify_bundle(dest)
        check_pages(dest)
        check_chrome(dest)


def test_snippets():
    import html

    index_path = ROOT / "forest/output/index.html"
    if not index_path.is_file():
        with tempfile.TemporaryDirectory() as tmpdir:
            assemble_bundle(Path(tmpdir))
    for page in (
        "index.html",
        "quickstart.html",
        "baux-0003.html",
        "baux-0008.html",
        "baux-0009.html",
    ):
        content = (index_path.parent / page).read_text(encoding="utf-8")
        snippets = [
            html.unescape(s)
            for s in re.findall(r"<pre[^>]*>(.*?)</pre>", content, flags=re.DOTALL)
            if "import baux" in s
        ]
        assert snippets, f"No runnable example in {page}"
        for snippet in snippets:
            ns: dict = {}
            exec(snippet, ns, ns)  # noqa: S102

    reference_pages = [
        index_path.parent / "baux-0007.html",
        *sorted(index_path.parent.glob("api-*.html")),
    ]
    count = 0
    for page in reference_pages:
        content = page.read_text(encoding="utf-8")
        for snippet in re.findall(r"<pre[^>]*>(.*?)</pre>", content, flags=re.DOTALL):
            if "import baux" in snippet:
                ns: dict = {}
                exec(html.unescape(snippet), ns, ns)  # noqa: S102
                count += 1
    assert count >= 9


def test_reference():
    import baux
    from baux import transforms

    trees = ROOT / "forest" / "trees"
    pages = [trees / "baux-0007.tree", *sorted(trees.glob("api-*.tree"))]
    content = "\n".join(page.read_text(encoding="utf-8") for page in pages)
    symbols = re.findall(r"\[data-symbol\]\{(baux\.[^}]+)\}", content)
    assert len(symbols) == len(set(symbols)) == 87
    for symbol in symbols:
        assert f"[id]{{{symbol}}}" in content, symbol
        assert f".html#{symbol})" in content, symbol

    checked = 0
    sig_re = re.compile(
        r"\[data-symbol\]\{baux\.(\w+)\}\[data-kind\]\{function\}"
        r".*?\\pre\{(.*?)\n\s*\}",
        flags=re.DOTALL,
    )
    for page in pages:
        for name, signature in sig_re.findall(page.read_text(encoding="utf-8")):
            check_signature(name, signature, baux, transforms)
            checked += 1
    assert checked >= 45


def write_synthetic(dest: Path) -> None:
    (dest / "assets").mkdir(parents=True, exist_ok=True)
    (dest / "style.css").write_text("body { margin: 0; }\n", encoding="utf-8")
    (dest / "katex.min.css").write_text(
        ".katex { font-size: 1em; }\n", encoding="utf-8"
    )
    (dest / "forester.js").write_text("export const ok = true;\n", encoding="utf-8")
    (dest / "assets/baux_ui.js").write_text("console.log('baux');\n", encoding="utf-8")
    (dest / "index.html").write_text(
        f"""<!DOCTYPE html>
<html xmlns="http://www.w3.org/1999/xhtml">
<head>
  <meta http-equiv="Content-Security-Policy" content="{_VALID_CSP}" />
  <link rel="stylesheet" href="style.css"></link>
  <link rel="stylesheet" href="katex.min.css" />
  <script type="module" src="forester.js"></script>
  <script type="text/javascript" src="assets/baux_ui.js" defer="defer"></script>
  <title>Baux</title>
</head>
<body>
  <a href="https://github.com/Kvutza/baux"
     target="_blank" rel="noopener noreferrer">GitHub</a>
</body>
</html>
""",
        encoding="utf-8",
    )
    stamp_sri(dest)


def assert_fails(bundle_dir: Path, expected_substr: str) -> None:
    try:
        check_security(bundle_dir)
    except RuntimeError as exc:
        assert expected_substr.lower() in str(exc).lower(), (
            f"Expected {expected_substr!r} in error message, got: {exc}"
        )
    else:
        raise AssertionError(
            f"Expected check_security() to fail with {expected_substr!r}, but it passed"
        )


def test_security():
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        base = tmp_path / "valid"
        write_synthetic(base)
        audit_security(
            base,
            tmp_path,
            stamp_sri=stamp_sri,
            check_security=check_security,
            assert_fails=assert_fails,
        )


def test_publictree():
    for retired in (
        "docs/site-argument.md",
        "admin/ops/publish_pages.py",
        "admin/ops/verify_pages.py",
        "admin/ops/build_repl.py",
        "admin/ops/security_audit.py",
        "admin/ops/pyodide_manifest.json",
    ):
        assert not (ROOT / retired).exists(), f"Retired file still present: {retired}"
    _baux("pages", "audit", "--skip-zizmor", "--skip-semgrep", "--skip-pip-audit")


def test_docs():
    proc = subprocess.run(
        [sys.executable, str(ROOT / "admin/tools/verify_docs.py")],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
