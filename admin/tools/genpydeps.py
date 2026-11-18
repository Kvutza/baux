"""Generate Buck2 third-party Python targets from uv.lock.

Buck2's prelude does not infer pip dependencies (see prebuilt_python_library
docs): this generator is the Reindeer analog for Python. Per package it
emits one remote_file per applicable (ABI, platform) wheel — pure wheels
shared, ABI/platform wheels selected via nested select on the root ABI
constraints (``//:py312``..) and platform config settings
(``//:macos-arm64`` etc.) — plus a prebuilt_python_library whose
``binary_src`` is that select, with dep edges from uv.lock metadata.
It also emits hermetic testenv genrules (pinned CPython bundle from
``//admin/toolchains`` plus emitted wheels unpacked into site-packages).
Output is committed and freshness-checked by lockparity.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

ABIS = ("3.12", "3.13", "3.14", "3.15")
PLATS = (
    ("osx-arm64", "//:macos-arm64", "macosx", "arm64"),
    ("linux-x86_64", "//:linux-x86_64", "linux", "x86_64"),
    ("linux-aarch64", "//:linux-arm64", "linux", "aarch64"),
)


def label(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def loadlock(root: Path) -> dict:
    return tomllib.loads((root / "uv.lock").read_text(encoding="utf-8"))


def packages(root: Path) -> list[dict]:
    doc = loadlock(root)
    out = []
    for pkg in doc.get("package", []):
        source = pkg.get("source") or {}
        if "editable" in source or "virtual" in source:
            continue
        out.append(pkg)
    out.sort(key=lambda p: label(p["name"]))
    return out


def tags(url: str) -> tuple[str, str, str] | None:
    filename = url.rsplit("/", 1)[-1]
    if not filename.endswith(".whl"):
        return None
    parts = filename[:-4].split("-")
    if len(parts) < 3:
        return None
    return parts[-3], parts[-2], parts[-1]


def wheelfor(pkg: dict, abi: str, plat: str) -> dict | None:
    short = abi.replace(".", "")
    best = None
    bestrank = 99
    for wheel in pkg.get("wheels") or []:
        parsed = tags(wheel["url"])
        if parsed is None:
            continue
        pyt, abit, plt = parsed
        platok = (
            plat == "osx-arm64"
            and "macosx" in plt
            and ("arm64" in plt or "universal2" in plt)
        )
        platok = platok or (
            plat == "linux-x86_64" and "x86_64" in plt and "linux" in plt
        )
        platok = platok or (
            plat == "linux-aarch64" and "aarch64" in plt and "linux" in plt
        )
        if abit == "none" and (plt == "any" or platok):
            rank = 2
        elif not platok:
            continue
        elif abit == f"cp{short}":
            rank = 0
        elif abit == "abi3" or pyt == "cp3":
            rank = 1
        else:
            continue
        if rank < bestrank:
            best = wheel
            bestrank = rank
    return best


def render(root: Path) -> str:
    pkgs = packages(root)
    chosen: dict[str, dict[tuple[str, str], dict]] = {}
    skipped = []
    for pkg in pkgs:
        name = label(pkg["name"])
        percombo = {}
        for abi in ABIS:
            for plat, _constraint, _osname, _cpu in PLATS:
                wheel = wheelfor(pkg, abi, plat)
                if wheel is not None:
                    percombo[(abi, plat)] = wheel
        if percombo:
            chosen[name] = percombo
        else:
            skipped.append(pkg["name"])
    lines = [
        "# AUTO-GENERATED from uv.lock by admin/tools/genpydeps.py.",
        "# Do not hand-edit; regenerate with:",
        "#   uv run --with click==8.5.0 python admin/tools/genpydeps.py",
        f"# Packages: {len(pkgs)} locked, {len(chosen)} emitted, "
        f"{len(skipped)} skipped (no applicable wheel).",
        f"# Skipped: {', '.join(sorted(skipped))}",
        "",
    ]
    wheelname: dict[tuple[str, str, str], str] = {}
    for name in sorted(chosen):
        percombo = chosen[name]
        uniq = {}
        for (abi, plat), wheel in sorted(percombo.items()):
            uniq.setdefault(wheel["url"], []).append((abi, plat))
        if len(uniq) == 1:
            wheel = next(iter(percombo.values()))
            wheelname[(name, "", "")] = name + "-wheel"
        else:
            for (abi, plat), _wheel in sorted(percombo.items()):
                key = (name, abi, plat)
                wheelname[key] = f"{name}-wheel-py{abi.replace('.', '')}-{plat}"
        emitted = set()
        for (abi, plat), wheel in sorted(percombo.items()):
            wname = (
                wheelname[(name, abi, plat)]
                if len(uniq) > 1
                else wheelname[(name, "", "")]
            )
            if wname in emitted:
                continue
            emitted.add(wname)
            filename = wheel["url"].rsplit("/", 1)[-1]
            lines.append("remote_file(")
            lines.append(f'    name = "{wname}",')
            lines.append(f'    url = "{wheel["url"]}",')
            lines.append(f'    sha256 = "{wheel["hash"].removeprefix("sha256:")}",')
            lines.append(f'    out = "{filename}",')
            lines.append(")")
            lines.append("")
        pkg = next(p for p in pkgs if label(p["name"]) == name)
        deps = []
        for dep in pkg.get("dependencies", []):
            depname = label(dep["name"])
            if depname in chosen and depname != name:
                deps.append(f"//admin/buck2/pythondeps:{depname}")
        lines.append("prebuilt_python_library(")
        lines.append(f'    name = "{name}",')
        lines.append('    visibility = ["PUBLIC"],')
        if len(uniq) == 1:
            lines.append(f'    binary_src = ":{name}-wheel",')
        else:
            lines.append("    binary_src = select({")
            for abi in ABIS:
                combos = {
                    plat: wheelname[(name, abi, plat)]
                    for (a, plat) in percombo
                    if a == abi
                }
                if not combos:
                    continue
                lines.append(f'        "//:py{abi.replace(".", "")}": select({{')
                for plat, _constraint, _o, _c in PLATS:
                    if plat in combos:
                        constraint = next(c for p, c, _o2, _c2 in PLATS if p == plat)
                        lines.append(f'            "{constraint}": ":{combos[plat]}",')
                first = next(iter(combos.values()))
                lines.append(f'            "DEFAULT": ":{first}",')
                lines.append("        }),")
            fk = next(iter(sorted(percombo)))
            firstany = wheelname.get((name, fk[0], fk[1])) or wheelname[(name, "", "")]
            lines.append(f'        "DEFAULT": ":{firstany}",')
            lines.append("    }),")
        if deps:
            lines.append("    deps = [")
            lines.extend(f'        "{dep}",' for dep in sorted(set(deps)))
            lines.append("    ],")
        lines.append(")")
        lines.append("")
    lines.append("# Hermetic test environments: pinned CPython bundle from")
    lines.append("# //admin/toolchains plus emitted wheels unpacked into")
    lines.append("# site-packages. Consumed via test_python() in python.bzl.")
    for abi in ABIS:
        short = abi.replace(".", "")
        for plat, constraint, _osname, _cpu in PLATS:
            bundle = f"toolchains//:py{short}-{plat}"
            members = []
            for name in sorted(chosen):
                wheel = chosen[name].get((abi, plat))
                if wheel is not None:
                    members.append((name, wheel))
            if not members:
                continue
            lines.append("genrule(")
            lines.append(f'    name = "testenv-py{short}-{plat}",')
            lines.append("    srcs = [")
            lines.append(f'        "{bundle}",')
            for name, _wheel in members:
                wname = wheelname.get((name, abi, plat)) or wheelname[(name, "", "")]
                lines.append(f'        ":{wname}",')
            lines.append("    ],")
            lines.append('    out = "testenv",')
            parts = []
            for membername, _mwheel in members:
                wname = (
                    wheelname.get((membername, abi, plat))
                    or wheelname[(membername, "", "")]
                )
                # zipfile -e drops Unix modes; restore from external_attr so
                # shipped executables (e.g. iree-compile) stay executable.
                parts.append(
                    f"$(location {bundle})/bin/python{abi} -c "
                    "'import zipfile,os,sys;"
                    "z=zipfile.ZipFile(sys.argv[1]);d=sys.argv[2];"
                    "[(z.extract(i,d),os.chmod(os.path.join(d,i.filename),"
                    "(i.external_attr>>16)&511)) "
                    "for i in z.infolist() if not i.filename.endswith(chr(47))]' "
                    f"$(location :{wname}) $OUT/lib/python{abi}/site-packages"
                )
            unzips = " && ".join(parts)
            lines.append(
                '    cmd = "mkdir -p $OUT && cp -R $(location '
                + bundle
                + ")/. $OUT/ && "
                + unzips
                + '",'
            )
            lines.append(f'    target_compatible_with = ["{constraint}"],')
            lines.append('    visibility = ["PUBLIC"],')
            lines.append(")")
            lines.append("")
    return "\n".join(lines)


def buildcli():
    # Click is imported lazily so render() stays usable under bare python3
    # (lockparity freshness gate runs inside verify_seals.py).
    import click

    @click.command()
    @click.option("--root", type=click.Path(file_okay=False), default=".")
    @click.option(
        "--output",
        type=click.Path(dir_okay=False),
        default="admin/buck2/pythondeps/BUCK",
    )
    def main(root: str, output: str) -> None:
        rootpath = Path(root)
        out = Path(output)
        resolved = out if out.is_absolute() else rootpath / out
        resolved.parent.mkdir(parents=True, exist_ok=True)
        resolved.write_text(render(rootpath), encoding="utf-8")
        click.echo(f"genpydeps: wrote {resolved}")

    return main


if __name__ == "__main__":
    buildcli()()
