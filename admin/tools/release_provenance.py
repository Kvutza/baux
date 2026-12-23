"""Resolve release tags and verify source and wheel versions before publishing."""

from __future__ import annotations

import configparser
import re
import subprocess
import tomllib
import zipfile
from collections.abc import Callable
from email.parser import Parser
from pathlib import Path

import click

PYTHON_ABIS = ("cp312", "cp313", "cp314", "cp315")
PLATFORM_TAGS = (
    "macosx_11_0_arm64",
    "manylinux_2_28_x86_64",
)


def git(root: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(root), *args], text=True, stderr=subprocess.PIPE
    ).strip()


def resolve_release(root: Path, tag: str) -> str:
    if not tag.startswith("v") or len(tag) == 1:
        raise ValueError("release tag must be v followed by the package version")
    ref = f"refs/tags/{tag}"
    git(root, "check-ref-format", ref)
    commit = git(root, "rev-parse", "--verify", f"{ref}^{{commit}}")
    verify_versions(root, commit, tag[1:])
    return commit


def version_errors(version: str, read: Callable[[str], str]) -> list[str]:
    """Return every release-version carrier that disagrees with `version`."""
    errors: list[str] = []

    def text(rel: str) -> str | None:
        try:
            return read(rel)
        except (OSError, subprocess.CalledProcessError) as error:
            errors.append(f"{rel}: unavailable ({error})")
            return None

    def toml_field(rel: str, keys: tuple[str, ...]) -> None:
        raw = text(rel)
        if raw is None:
            return
        try:
            value: object = tomllib.loads(raw)
        except (tomllib.TOMLDecodeError, ValueError) as error:
            errors.append(f"{rel}: invalid TOML ({error})")
            return
        for key in keys:
            if not isinstance(value, dict) or key not in value:
                errors.append(f"{rel}: missing {'.'.join(keys)}")
                return
            value = value[key]
        if value != version:
            errors.append(f"{rel}: version {value!r} != {version!r}")

    toml_field("Cargo.toml", ("workspace", "package", "version"))
    toml_field("pyproject.toml", ("project", "version"))
    for manifest in (
        "rust/crates/cuda/Cargo.toml",
        "rust/crates/cuda/device/Cargo.toml",
    ):
        toml_field(manifest, ("package", "version"))
    raw = text(".buckconfig")
    if raw is not None:
        buck = configparser.ConfigParser()
        try:
            buck.read_string(raw)
            found = buck["baux"]["release_version"]
        except (configparser.Error, KeyError) as error:
            errors.append(f".buckconfig: missing release_version ({error})")
        else:
            if found != version:
                errors.append(f".buckconfig: version {found!r} != {version!r}")
    patterns = (
        (
            "BUCK",
            r'read_config\("baux", "release_version", "([^"]+)"\)',
        ),
        (
            "admin/buck2/cuda/defs.bzl",
            r'read_config\("baux", "release_version", "([^"]+)"\)',
        ),
        ("admin/targets.bzl", r'"version":\s*"([^"]+)"'),
        (
            "rust/crates/cuda/BUCK",
            r'"CARGO_PKG_VERSION",\s*"([^"]+)"',
        ),
        (
            "MODULE.bazel",
            r'module\(\s*name = "baux",\s*version = "([^"]+)"',
        ),
        (
            "BUILD.bazel",
            r'py_wheel\([\s\S]*?\n\s*version = "([^"]+)"',
        ),
        ("python/baux/__init__.py", r'return "(\d+\.\d+\.\d+)"'),
    )
    for rel, pattern in patterns:
        raw = text(rel)
        if raw is None:
            continue
        found = set(re.findall(pattern, raw))
        if found != {version}:
            errors.append(f"{rel}: versions {sorted(found)} != {version!r}")
    return errors


def verify_versions(root: Path, commit: str, version: str) -> None:
    errors = version_errors(version, lambda rel: git(root, "show", f"{commit}:{rel}"))
    if errors:
        raise ValueError(
            f"release {version} disagrees with package versions: {'; '.join(errors)}"
        )


def verify_checkout(root: Path, tag: str, commit: str) -> None:
    if resolve_release(root, tag) != commit:
        raise ValueError("release tag moved after resolution")
    if git(root, "rev-parse", "HEAD") != commit:
        raise ValueError("checkout is not the resolved release commit")
    if git(root, "status", "--porcelain", "--untracked-files=no"):
        raise ValueError("release checkout contains modified tracked files")


def wheel_names(version: str, platform_tags: tuple[str, ...]) -> set[str]:
    return {
        f"baux-{version}-{abi}-{abi}-{platform_tag}.whl"
        for abi in PYTHON_ABIS
        for platform_tag in platform_tags
    }


def verify_wheels(
    directory: Path, version: str, platform_tags: tuple[str, ...] = PLATFORM_TAGS
) -> None:
    wheels = sorted(directory.glob("*.whl"))
    if not wheels:
        raise ValueError("no release wheels found")
    actual = {wheel.name for wheel in wheels}
    expected = wheel_names(version, platform_tags)
    if actual != expected:
        missing = sorted(expected - actual)
        unexpected = sorted(actual - expected)
        raise ValueError(
            "release wheels do not match expected set: "
            f"missing={missing}, unexpected={unexpected}"
        )
    for wheel in wheels:
        with zipfile.ZipFile(wheel) as archive:
            metadata_paths = [
                name
                for name in archive.namelist()
                if name.endswith(".dist-info/METADATA")
            ]
            if len(metadata_paths) != 1:
                raise ValueError(f"expected one wheel metadata document: {wheel.name}")
            metadata = Parser().parsestr(archive.read(metadata_paths[0]).decode())
        if metadata.get_all("Name") != ["baux"] or metadata.get_all("Version") != [
            version
        ]:
            raise ValueError(f"wheel metadata disagrees with release: {wheel.name}")


def verify_release(
    root: Path,
    tag: str,
    commit: str | None,
    platform_tags: tuple[str, ...],
    wheels: Path | None,
) -> str:
    """Resolve the source identity and check every requested release artifact."""
    resolved = resolve_release(root, tag)
    if commit:
        verify_checkout(root, tag, commit)
    if wheels:
        verify_wheels(wheels, tag[1:], platform_tags or PLATFORM_TAGS)
    return resolved


def _runmain(
    tag: str,
    commit: str | None,
    platform_tags: tuple[str, ...],
    wheels: Path | None,
) -> None:
    root = Path.cwd()
    try:
        resolved = verify_release(root, tag, commit, platform_tags, wheels)
    except (OSError, subprocess.CalledProcessError, ValueError) as error:
        raise click.ClickException(str(error)) from error
    click.echo(f"tag={tag}\ncommit={resolved}")


main: click.Command = click.Command(
    name="main",
    callback=_runmain,
    help=__doc__,
    params=[
        click.Argument(["tag"]),
        click.Option(["--commit"]),
        click.Option(
            ["--platform-tag", "platform_tags"],
            multiple=True,
            type=click.Choice(PLATFORM_TAGS),
        ),
        click.Option(
            ["--wheels"],
            type=click.Path(exists=True, file_okay=False, path_type=Path),
        ),
    ],
)


if __name__ == "__main__":
    main()
