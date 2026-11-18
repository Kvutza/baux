"""Lock parity and generated-BUCK freshness gates for ./baux check.

Parity: exact ``==`` pins declared once in pyproject.toml must resolve
in both uv.lock and pixi.lock (loose ranges are solver freedom).
Freshness: admin/buck2/pythondeps/BUCK must byte-match a fresh render
from uv.lock via genpydeps.
"""

from __future__ import annotations

import re
import sys
import tomllib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from genpydeps import render


def normalize(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def uvpackages(root: Path) -> dict[str, set[str]]:
    doc = tomllib.loads((root / "uv.lock").read_text(encoding="utf-8"))
    out: dict[str, set[str]] = {}
    for pkg in doc.get("package", []):
        source = pkg.get("source") or {}
        if "editable" in source or "virtual" in source:
            continue
        out.setdefault(normalize(pkg["name"]), set()).add(pkg["version"])
    return out


def pixipackages(root: Path) -> dict[str, set[str]]:
    # pixi.lock is YAML; PyPI entries are wheel URLs carrying name+version.
    # Conda-sourced packages have no uv equivalent and are excluded here.
    text = (root / "pixi.lock").read_text(encoding="utf-8")
    out: dict[str, set[str]] = {}
    for url in re.findall(r"https://files\.pythonhosted\.org/\S+?\.whl", text):
        filename = url.rsplit("/", 1)[-1].removesuffix(".whl")
        match = re.match(r"(.+?)-([0-9][^-]*)-", filename)
        if match:
            name = normalize(match.group(1).replace("_", "-"))
            out.setdefault(name, set()).add(match.group(2))
    return out


def exactpins(root: Path) -> dict[str, set[str]]:
    """Exact ``==`` pins declared in pyproject (the parity intent)."""
    doc = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    specs: list[str] = list(doc.get("project", {}).get("dependencies", []))
    for values in (doc.get("project", {}).get("optional-dependencies") or {}).values():
        specs.extend(values)
    for values in (doc.get("dependency-groups") or {}).values():
        specs.extend(v for v in values if isinstance(v, str))
    out: dict[str, set[str]] = {}
    for spec in specs:
        match = re.match(r"([A-Za-z0-9_.-]+)(\[[^\]]*\])?==([^;\s]+)", spec)
        if match:
            out.setdefault(normalize(match.group(1)), set()).add(match.group(3).strip())
    return out


def checkparity(root: Path) -> list[str]:
    # Invariant: declarations live once in pyproject, so exact pins must
    # resolve identically in both locks. Loose ranges may resolve to
    # different maxima per solver/environment (pixi solves per env across
    # py312-py315; uv solves one universal resolution) — that is solver
    # freedom, not drift. Pixi-only system deps are out of scope here.
    uv = uvpackages(root)
    pixi = pixipackages(root)
    errors = []
    for name, versions in sorted(exactpins(root).items()):
        for version in sorted(versions):
            if version not in uv.get(name, set()):
                errors.append(f"lock parity: {name}=={version} missing from uv.lock")
            if version not in pixi.get(name, set()):
                errors.append(f"lock parity: {name}=={version} missing from pixi.lock")
    return errors


def checkfresh(root: Path) -> list[str]:
    generated = root / "admin/buck2/pythondeps/BUCK"
    if not generated.is_file():
        return ["pythondeps BUCK missing (run admin/tools/genpydeps.py)"]
    if generated.read_text(encoding="utf-8") != render(root):
        return ["admin/buck2/pythondeps/BUCK stale (rerun genpydeps.py)"]
    return []


def checks(root: Path) -> list[str]:
    return checkparity(root) + checkfresh(root)
