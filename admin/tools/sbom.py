"""Generate a CycloneDX SBOM from Cargo.lock and admin/pins.json.

Components carry qualified hash algorithms (CycloneDX ``hashes`` entries)
and package-url purls, so the inventory is consumable by standard SBOM
tooling instead of hand-maintained lock TOMLs.
"""

from __future__ import annotations

import datetime
import json
import tomllib
from pathlib import Path

import click


def fromcargo(root: Path) -> list[dict]:
    doc = tomllib.loads((root / "Cargo.lock").read_text(encoding="utf-8"))
    components = []
    for pkg in doc.get("package", []):
        name = pkg.get("name")
        version = pkg.get("version")
        if not name or not version:
            continue
        component = {
            "type": "library",
            "bom-ref": f"pkg:cargo/{name}@{version}",
            "name": name,
            "version": version,
            "purl": f"pkg:cargo/{name}@{version}",
        }
        checksum = pkg.get("checksum")
        if checksum:
            component["hashes"] = [{"alg": "SHA-256", "content": checksum}]
        source = pkg.get("source")
        if source:
            component["externalReferences"] = [{"type": "distribution", "url": source}]
        components.append(component)
    return components


def frompins(root: Path) -> list[dict]:
    doc = json.loads((root / "admin/pins.json").read_text(encoding="utf-8"))
    components = []
    for name, entry in sorted(doc.items()):
        if not isinstance(entry, dict) or "version" not in entry:
            continue
        version = str(entry["version"])
        component = {
            "type": "library",
            "bom-ref": f"pkg:generic/{name}@{version}",
            "name": name,
            "version": version,
            "purl": f"pkg:generic/{name}@{version}",
        }
        url = entry.get("url")
        if url:
            component["externalReferences"] = [{"type": "distribution", "url": url}]
        components.append(component)
    return components


def build(root: Path) -> dict:
    components = fromcargo(root) + frompins(root)
    components.sort(key=lambda c: c.get("purl", ""))
    stamp = datetime.datetime.now(datetime.UTC).isoformat()
    return {
        "bomFormat": "CycloneDX",
        "specVersion": "1.6",
        "version": 1,
        "metadata": {
            "timestamp": stamp,
            "tools": [{"vendor": "Baux", "name": "baux-sbom", "version": "1.0.0"}],
        },
        "components": components,
    }


def _runmain(root: str, output: str) -> None:
    rootpath = Path(root)
    out = Path(output)
    doc = build(rootpath)
    resolved = out if out.is_absolute() else rootpath / out
    resolved.parent.mkdir(parents=True, exist_ok=True)
    resolved.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    click.echo(f"sbom: wrote {len(doc['components'])} components to {resolved}")


main: click.Command = click.Command(
    name="main",
    callback=_runmain,
    params=[
        click.Option(["--root"], type=click.Path(file_okay=False), default="."),
        click.Option(
            ["--output"],
            type=click.Path(dir_okay=False),
            default=".cache/kpop/sbom.cdx.json",
        ),
    ],
)


if __name__ == "__main__":
    main()
