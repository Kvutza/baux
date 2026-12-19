import configparser
import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def read_version(path: Path, key: tuple[str, ...]) -> str:
    with path.open("rb") as file:
        data: object = tomllib.load(file)
    for part in key:
        if not isinstance(data, dict):
            raise TypeError(f"expected mapping at {part!r} in {path}")
        data = data[part]
    if not isinstance(data, str):
        raise TypeError(f"expected string at {key!r} in {path}")
    return data


def _bazelver(path: Path, pattern: str) -> str:
    matches = re.findall(pattern, path.read_text(encoding="utf-8"))
    assert len(matches) == 1, f"{path}: expected 1 version match, got {matches}"
    return matches[0]


def _extradist(dep: str, extra: str) -> str:
    base, sep, marker = dep.partition(";")
    if not sep:
        return f'{dep}; extra == "{extra}"'
    marker = marker.strip().replace("'", '"')
    return f'{base.strip()}; {marker} and extra == "{extra}"'


def test_version() -> None:
    config = configparser.ConfigParser()
    config.read(ROOT / ".buckconfig")
    versions = {
        read_version(ROOT / "Cargo.toml", ("workspace", "package", "version")),
        read_version(ROOT / "pyproject.toml", ("project", "version")),
        read_version(ROOT / "rust/crates/cuda/Cargo.toml", ("package", "version")),
        read_version(
            ROOT / "rust/crates/cuda/device/Cargo.toml", ("package", "version")
        ),
        config["baux"]["release_version"],
        _bazelver(
            ROOT / "MODULE.bazel",
            r'module\(\s*name = "baux",\s*version = "([^"]+)"',
        ),
        _bazelver(
            ROOT / "BUILD.bazel",
            r'py_wheel\([\s\S]*?\n\s*version = "([^"]+)"',
        ),
    }
    assert len(versions) == 1, versions


def test_metadata() -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))[
        "project"
    ]
    req_py = project["requires-python"]
    deps: list[str] = list(project["dependencies"])
    extras: dict[str, list[str]] = dict(project["optional-dependencies"])

    pack = (ROOT / "admin/buck2/wheel/pack.rs").read_text(encoding="utf-8")
    expected_lines = [f"Requires-Dist: {dep}" for dep in deps]
    for extra, items in extras.items():
        expected_lines.append(f"Provides-Extra: {extra}")
        expected_lines.extend(
            f"Requires-Dist: {_extradist(item, extra)}" for item in items
        )
    actual_lines = [
        line.replace('\\"', '"')
        for line in re.findall(
            r'"((?:Requires-Dist|Provides-Extra): (?:\\.|[^"\\\n])+)\\n"', pack
        )
    ]
    assert actual_lines == expected_lines

    bazel = (ROOT / "BUILD.bazel").read_text(encoding="utf-8")
    assert f'python_requires = "{req_py}"' in bazel
    for dep in deps:
        assert f'"{dep}"' in bazel
    for extra, items in extras.items():
        assert f'"{extra}":' in bazel
        for item in items:
            assert f'"{item}"' in bazel
