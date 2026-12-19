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


def _abi3ok(pyt: str, abi_num: int) -> bool:
    for part in pyt.split("."):
        if part in ("cp3", "py3"):
            return True
        if part.startswith("cp") and part[2:].isdigit() and int(part[2:]) <= abi_num:
            return True
    return False


def _nonetagsok(pyt: str, short: str) -> bool:
    parts = pyt.split(".")
    if any(p in ("py3", "cp3") for p in parts):
        return True
    return f"cp{short}" in parts or f"py{short}" in parts


def wheelfor(pkg: dict, abi: str, plat: str) -> dict | None:
    short = abi.replace(".", "")
    abi_num = int(short)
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
        if abit == "none" and (plt == "any" or platok) and _nonetagsok(pyt, short):
            rank = 2
        elif not platok:
            continue
        elif abit == f"cp{short}":
            rank = 0
        elif abit == "abi3" and _abi3ok(pyt, abi_num):
            rank = 1
        else:
            continue
        if rank < bestrank:
            best = wheel
            bestrank = rank
    return best


PLAT_MAP = {plat: constraint for plat, constraint, _, _ in PLATS}


def _pickwheels(
    pkgs: list[dict],
) -> tuple[dict[str, dict[tuple[str, str], dict]], list[str]]:
    chosen: dict[str, dict[tuple[str, str], dict]] = {}
    skipped: list[str] = []
    for pkg in pkgs:
        percombo = {
            (abi, plat): wheel
            for abi in ABIS
            for plat, _c, _o, _cpu in PLATS
            if (wheel := wheelfor(pkg, abi, plat)) is not None
        }
        if percombo:
            chosen[label(pkg["name"])] = percombo
        else:
            skipped.append(pkg["name"])
    return chosen, skipped


def _header(pkgs: list[dict], chosen: dict, skipped: list[str]) -> list[str]:
    return [
        "# AUTO-GENERATED from uv.lock by admin/tools/genpydeps.py.",
        "# Do not hand-edit; regenerate with:",
        "#   uv run --with click==8.5.0 python admin/tools/genpydeps.py",
        f"# Packages: {len(pkgs)} locked, {len(chosen)} emitted, "
        f"{len(skipped)} skipped (no applicable wheel).",
        f"# Skipped: {', '.join(sorted(skipped))}",
        "",
        'load("//admin/buck2:python.bzl", "pick_wheel", "wheel_compat")',
        "",
        'constraint_setting(name = "wheel_compat")',
        "",
        "constraint_value(",
        '    name = "unsupported",',
        '    constraint_setting = ":wheel_compat",',
        ")",
        "",
    ]


def _wheelnames(
    name: str, percombo: dict[tuple[str, str], dict]
) -> tuple[bool, dict[tuple[str, str], str]]:
    single = len({wheel["url"] for wheel in percombo.values()}) == 1
    if single:
        return True, {combo: f"{name}-wheel" for combo in percombo}
    return False, {
        (abi, plat): f"{name}-wheel-py{abi.replace('.', '')}-{plat}"
        for abi, plat in sorted(percombo)
    }


def _emitwheels(
    percombo: dict[tuple[str, str], dict], names: dict[tuple[str, str], str]
) -> list[str]:
    lines: list[str] = []
    emitted: set[str] = set()
    for combo, wheel in sorted(percombo.items()):
        wname = names[combo]
        if wname in emitted:
            continue
        emitted.add(wname)
        filename = wheel["url"].rsplit("/", 1)[-1]
        sha = wheel["hash"].removeprefix("sha256:")
        lines.extend(
            [
                "remote_file(",
                f'    name = "{wname}",',
                f'    url = "{wheel["url"]}",',
                f'    sha256 = "{sha}",',
                f'    out = "{filename}",',
                ")",
                "",
            ]
        )
    return lines


def _emitbyabi(
    percombo: dict[tuple[str, str], dict], names: dict[tuple[str, str], str]
) -> list[str]:
    lines = ["{"]
    for abi in ABIS:
        combos = {plat: names[(a, plat)] for a, plat in percombo if a == abi}
        if not combos:
            continue
        lines.append(f'        "{abi}": {{')
        lines.extend(
            f'            "{PLAT_MAP[plat]}": ":{combos[plat]}",'
            for plat in PLAT_MAP
            if plat in combos
        )
        lines.append("        },")
    lines.append("    }")
    return lines


def _emitselect(
    percombo: dict[tuple[str, str], dict], names: dict[tuple[str, str], str]
) -> list[str]:
    byabi = _emitbyabi(percombo, names)
    byabi[0] = "    binary_src = pick_wheel(" + byabi[0]
    byabi[-1] = byabi[-1] + "),"
    return byabi


def _emitcompat(
    percombo: dict[tuple[str, str], dict], names: dict[tuple[str, str], str]
) -> list[str]:
    if len(percombo) == len(ABIS) * len(PLATS):
        return []
    byabi = _emitbyabi(percombo, names)
    byabi[0] = "    target_compatible_with = wheel_compat(" + byabi[0]
    byabi[-1] = byabi[-1] + "),"
    return byabi


def _emitlib(
    name: str,
    pkg: dict,
    chosen: dict[str, dict[tuple[str, str], dict]],
    single: bool,
    names: dict[tuple[str, str], str],
) -> list[str]:
    deps = sorted(
        {
            f"//admin/buck2/pythondeps:{depname}"
            for dep in pkg.get("dependencies", [])
            if (depname := label(dep["name"])) in chosen and depname != name
        }
    )
    lines = [
        "prebuilt_python_library(",
        f'    name = "{name}",',
        '    visibility = ["PUBLIC"],',
    ]
    if single:
        lines.append(f'    binary_src = ":{name}-wheel",')
    else:
        lines.extend(_emitselect(chosen[name], names))
    lines.extend(_emitcompat(chosen[name], names))
    if deps:
        lines.append("    deps = [")
        lines.extend(f'        "{dep}",' for dep in deps)
        lines.append("    ],")
    lines.extend([")", ""])
    return lines


def _unzipcmd(bundle: str, abi: str, wname: str) -> str:
    # zipfile -e drops Unix modes; restore from external_attr so
    # shipped executables (e.g. iree-compile) stay executable.
    return (
        f"$(location {bundle})/bin/python{abi} -c "
        "'import zipfile,os,sys;"
        "z=zipfile.ZipFile(sys.argv[1]);d=sys.argv[2];"
        "[(z.extract(i,d),os.chmod(os.path.join(d,i.filename),"
        "(i.external_attr>>16)&511)) "
        "for i in z.infolist() if not i.filename.endswith(chr(47))]' "
        f"$(location :{wname}) $OUT/lib/python{abi}/site-packages"
    )


def _emittestenv(
    abi: str,
    plat: str,
    constraint: str,
    chosen: dict[str, dict[tuple[str, str], dict]],
    wheelname: dict[tuple[str, str, str], str],
) -> list[str]:
    members = [name for name in sorted(chosen) if (abi, plat) in chosen[name]]
    if not members:
        return []
    short = abi.replace(".", "")
    bundle = f"toolchains//:py{short}-{plat}"
    wnames = [wheelname[(name, abi, plat)] for name in members]
    unzips = " && ".join(_unzipcmd(bundle, abi, wname) for wname in wnames)
    return [
        "genrule(",
        f'    name = "testenv-py{short}-{plat}",',
        "    srcs = [",
        f'        "{bundle}",',
        *(f'        ":{wname}",' for wname in wnames),
        "    ],",
        '    out = "testenv",',
        f'    cmd = "mkdir -p $OUT && cp -R $(location {bundle})/. $OUT/ && {unzips}",',
        f'    target_compatible_with = ["{constraint}"],',
        '    visibility = ["PUBLIC"],',
        ")",
        "",
    ]


def render(root: Path) -> str:
    pkgs = packages(root)
    by_name = {label(pkg["name"]): pkg for pkg in pkgs}
    chosen, skipped = _pickwheels(pkgs)
    lines = _header(pkgs, chosen, skipped)
    wheelname: dict[tuple[str, str, str], str] = {}
    for name in sorted(chosen):
        single, names = _wheelnames(name, chosen[name])
        for (abi, plat), wname in names.items():
            wheelname[(name, abi, plat)] = wname
        lines.extend(_emitwheels(chosen[name], names))
        lines.extend(_emitlib(name, by_name[name], chosen, single, names))
    lines.extend(
        [
            "# Hermetic test environments: pinned CPython bundle from",
            "# //admin/toolchains plus emitted wheels unpacked into",
            "# site-packages. Consumed via test_python() in python.bzl.",
        ]
    )
    for abi in ABIS:
        for plat, constraint, _osname, _cpu in PLATS:
            lines.extend(_emittestenv(abi, plat, constraint, chosen, wheelname))
    return "\n".join(lines)


def buildcli():
    # Click is imported lazily so render() stays usable under bare python3
    # (lockparity freshness gate runs inside verify_seals.py).
    import click

    def main(root: str, output: str) -> None:
        rootpath = Path(root)
        out = Path(output)
        resolved = out if out.is_absolute() else rootpath / out
        resolved.parent.mkdir(parents=True, exist_ok=True)
        resolved.write_text(render(rootpath), encoding="utf-8")
        click.echo(f"genpydeps: wrote {resolved}")

    return click.Command(
        name="main",
        callback=main,
        params=[
            click.Option(["--root"], type=click.Path(file_okay=False), default="."),
            click.Option(
                ["--output"],
                type=click.Path(dir_okay=False),
                default="admin/buck2/pythondeps/BUCK",
            ),
        ],
    )


if __name__ == "__main__":
    buildcli()()
